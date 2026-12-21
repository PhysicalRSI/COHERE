"""Move one TCP to a base-frame target or by a relative step.

Poses use metres and unit wxyz quaternions. Rotations use degrees about the
forward, left and up axes of the selected frame. Orientation search checks
each candidate against the backend before selecting a target.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

if __package__ in (None, ""):                       # run as a script: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from robot import motion, reach  # noqa: E402
from tools import _common  # noqa: E402

MODES = ("absolute", "relative")
FRAMES = tuple(_common.FRAME_AXES)                 # relative mode: base / tool
MAX_MOVE_M = 0.65                                  # absolute: the target position from the reference pose
MAX_TURN_DEG = 90.0                                # relative: each angle
QUAT_TOLERANCE = motion.QUAT_TOLERANCE
# TCP +z points straight down (0, 0, -1).
TOP_DOWN_QUAT = (0.0, math.sqrt(0.5), math.sqrt(0.5), 0.0)
FREE_MODES = ("none", "yaw", "yaw180", "orientation")
MAX_CHECK_FRAMES = 400            # free-axis search budget: path frames over all candidates (a path started is finished)
ANGLES = ("roll_deg", "pitch_deg", "yaw_deg")

SPEC = {
    "name": "move_to_pose",
    "version": 1,
    "tier": "primitive",
    "origin": "seed",
    "moves_robot": True,
    "description": (
        "Move one arm's TCP in a straight line. mode=\"absolute\": to pose [x, y, z, qw, qx, qy, qz] or xyz in the "
        "arm's own base frame (xyz: orientation from top_down, or kept; plus roll_deg/pitch_deg/yaw_deg). "
        "mode=\"relative\": by xyz [dx, dy, dz] metres and/or roll_deg/pitch_deg/yaw_deg about the TCP point, along "
        "frame=\"base\" (forward/left/up = base x/y/z) or \"tool\" (the TCP's own: forward along the fingers, left, "
        "up). Optional free yaw/orientation search (none, yaw, yaw180, orientation) around the target xyz. Runs "
        "until the arm settles; never commands the gripper."
    ),
    "params": {
        "type": "object",
        "required": ["arm", "mode"],
        "additionalProperties": False,
        "properties": {
            "arm": {"type": "string", "enum": ["left", "right"], "description": "which arm to move"},
            "mode": {"type": "string", "enum": list(MODES),
                     "description": "absolute: go to pose or xyz in the arm's base frame; relative: move by xyz "
                                    "and/or roll_deg/pitch_deg/yaw_deg along frame (base | tool, required), from "
                                    "the reference pose"},
            "frame": {"type": "string", "enum": list(FRAMES),
                      "description": "relative mode only (required there): the forward / left / up axes of xyz and "
                                     "the angles: base = the arm's base x / y / z; tool = the TCP's own at the "
                                     "reference pose: TCP +z (along the fingers) / +x / +y"},
            "pose": {"type": "array", "minItems": 7, "maxItems": 7, "items": {"type": "number"},
                     "description": "absolute only: full target TCP pose [x, y, z, qw, qx, qy, qz] in the arm's base "
                                    "frame (metres + unit wxyz quaternion)"},
            "xyz": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"},
                    "description": "absolute: target TCP position [x, y, z] in metres in the arm's base frame (when "
                                   "pose is omitted); relative: displacement [dx, dy, dz] metres along frame's "
                                   "forward / left / up, norm <= 0.25"},
            "top_down": {"type": "boolean", "default": False,
                         "description": "absolute only: when true (with xyz), orient fingers straight down (-z) "
                                        "before applying roll_deg/pitch_deg/yaw_deg; when false and no angles, keep "
                                        "current orientation"},
            "roll_deg": {"type": "number", "default": 0.0, "minimum": -180, "maximum": 180,
                         "description": "degrees; absolute: extra roll about tool approach (+z); relative: about "
                                        "frame's forward axis, |.| <= 90"},
            "pitch_deg": {"type": "number", "default": 0.0, "minimum": -180, "maximum": 180,
                          "description": "degrees; absolute: extra pitch about tool +x; relative: about frame's left "
                                         "axis, |.| <= 90"},
            "yaw_deg": {"type": "number", "default": 0.0, "minimum": -180, "maximum": 180,
                        "description": "degrees; absolute: extra yaw about base +z when top_down=true, else about "
                                       "tool +y; relative: about frame's up axis, |.| <= 90"},
            "free": {"type": "string", "enum": list(FREE_MODES), "default": "none",
                     "description": "automatic collision/IK-safe orientation search around target xyz: none, yaw "
                                    "(360 deg around approach), yaw180 (0/180 jaw symmetry), or orientation "
                                    "(tilted + yaw candidates)"},
            **{k: v for k, v in _common.MOVE_PARAMS.items() if k != "arm"},
        },
    },
}


def _check_quat(q, name):
    norm = math.hypot(*q)
    if not math.isfinite(norm) or abs(norm - 1.0) > QUAT_TOLERANCE:
        raise _common.SkillError(
            f"{name} quaternion norm {norm:.4f} must be within 1 ± {QUAT_TOLERANCE} (order is [qw, qx, qy, qz])"
        )
    return _common.unit(list(q))                    # its sign kept: the target and planned_end show it as given


def _choose_candidate(robot, arm, ref_pose, candidates):
    """Select among checked poses only. Backend failures propagate to the caller."""
    state = _common.read_state(robot)
    session = _common.attach(robot, state) if _common.daemon_alive(state) else None
    ordered = sorted(candidates, key=lambda pose: round(reach.deviation_deg(candidates[0], pose), 3))
    reply = reach.reachable(robot, arm, ordered, after={arm: list(ref_pose)}, session=session,
                            max_frames=MAX_CHECK_FRAMES, stop=reach.is_good)
    if not reply.get("ok"):
        raise _common.SkillError(reply.get("error") or "no reachable orientation found",
                                 reply.get("error_code") or "IK_REJECTED")
    results = reply.get("results") or []
    best = reach.best_index(ordered, results)
    if best is None:
        first = results[0] if results else {}
        code = first.get("error_code") or "IK_REJECTED"
        raise _common.SkillError(f"{reach.candidates_line(results)}; requested orientation: "
                                 + (first.get("why") or "not checked"), code)
    return ordered[best], {"station_checked": True, "deviation_deg": round(reach.deviation_deg(candidates[0], ordered[best]), 1),
                           "candidates": reach.candidates_line(results)}


def run(arm, *, mode=None, pose=None, xyz=None, top_down=False, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0,
        frame=None, free="none", robot=None, duration_s=None, reference="commanded", dry_run=False, wait=True,
        timeout_s=None):
    """Move ``arm``'s TCP in a straight line to an absolute target (``mode`` "absolute") or by a step along ``frame``
    ("relative"). -> result dict (never raises)."""
    parsed = {}
    relative = mode == "relative"

    def prepare():
        if mode not in MODES:
            raise _common.SkillError('mode is required: "absolute" (pose or xyz) or "relative" (frame + xyz and/or '
                                     'roll_deg/pitch_deg/yaw_deg)' + ("" if mode is None else f"; got {mode!r}"))
        if free not in FREE_MODES:
            raise _common.SkillError(f"free must be one of {', '.join(FREE_MODES)} (got {free!r})")
        if not isinstance(top_down, bool):
            raise _common.SkillError(f"top_down must be a boolean (got {top_down!r})")
        limit = MAX_TURN_DEG if relative else 180.0
        angles = {name: _common.number(raw, name) for name, raw in zip(ANGLES, (roll_deg, pitch_deg, yaw_deg))}
        for name, val in angles.items():
            if abs(val) > limit:
                raise _common.SkillError(f"|{name}| must be <= {limit:g} degrees (got {val:g})")
        parsed.update(angles, top_down=top_down)

        if relative:
            wrong = [name for name, given in (("pose", pose is not None), ("top_down", top_down)) if given]
            if wrong:
                raise _common.SkillError(f"{'/'.join(wrong)} only with mode=\"absolute\"; mode=\"relative\" takes "
                                         "frame, xyz [dx, dy, dz] and roll_deg/pitch_deg/yaw_deg")
            step = _common.relative_xyz(frame, xyz, 'mode="relative"')
            if not any(step) and not any(angles.values()):
                raise _common.SkillError("all components are 0: give a nonzero xyz [dx, dy, dz] and/or "
                                         "roll_deg/pitch_deg/yaw_deg")
            parsed["step"] = step
            return {"mode": mode, "frame": frame, "xyz": _common.rounded(step), **angles, "free": free}

        if frame is not None:
            raise _common.SkillError('frame is only for mode="relative"; absolute pose / xyz are in the arm\'s base '
                                     "frame")
        if (pose is None) == (xyz is None):
            raise _common.SkillError("give exactly one of 'pose' or 'xyz' (not both, not neither)")
        if pose is not None:
            if top_down:
                raise _common.SkillError("do not pass top_down=True together with 'pose'")
            pose_vals = _common.vector(pose, 7, "pose")
            pose_vals = pose_vals[:3] + _check_quat(pose_vals[3:], "pose")
            parsed["pose"] = pose_vals
            return {"mode": mode, "pose": _common.rounded(pose_vals), **angles, "top_down": False, "free": free}
        xyz_vals = _common.vector(xyz, 3, "xyz")
        parsed["xyz"] = xyz_vals
        return {"mode": mode, "xyz": _common.rounded(xyz_vals), **angles, "top_down": top_down, "free": free}

    def plan(ref_pose):
        angles = {name: parsed[name] for name in ANGLES}
        extra = {}
        if relative:
            target_base, step = _common.relative_target(ref_pose, frame, parsed["step"], **angles)
            extra["translation_base_m"] = _common.rounded(step)
        elif "pose" in parsed:
            target_base = parsed["pose"][:3] + _common.signed_like(
                _common.turned(parsed["pose"][3:], "tool", **angles), parsed["pose"][3:])
        elif parsed["top_down"]:
            r_deg, p_deg, y_deg = angles.values()
            q0 = _common.quat_mul(_common.axis_angle_quat((0, 0, 1), y_deg), TOP_DOWN_QUAT) if y_deg else list(TOP_DOWN_QUAT)
            if p_deg:
                q0 = _common.quat_mul(q0, _common.axis_angle_quat((1, 0, 0), p_deg))
            if r_deg:
                q0 = _common.quat_mul(q0, _common.axis_angle_quat((0, 0, 1), r_deg))
            target_base = parsed["xyz"] + _common.canonical(q0)
        else:
            target_base = list(parsed["xyz"]) + _common.signed_like(_common.turned(ref_pose[3:], "tool", **angles),
                                                                    ref_pose[3:])

        dist = math.dist(target_base[:3], ref_pose[:3])
        if dist > MAX_MOVE_M:
            raise _common.SkillError(f"target is {dist:.3f} m from reference (> {MAX_MOVE_M:g} m)")

        if free == "none":
            return target_base, extra
        # a dry run checks the same way (bounded: MAX_CHECK_FRAMES)
        chosen, info = _choose_candidate(_common.pick_robot(robot), arm, ref_pose,
                                         reach.candidate_poses(target_base, free))
        return chosen, {**extra, "free": free, "chosen_pose": _common.rounded(chosen), **info}

    def achieved(ref, after):
        change = _common.pose_change(ref, after)      # + target_error_mm (move_tcp)
        if relative:
            move, turn = _common.relative_change(frame, ref, after)
            change.update(delta_xyz_m=_common.rounded(move, 5), rotvec_deg=_common.rounded(turn, 3))
        return change

    return _common.move_tcp(
        SPEC, arm, prepare, plan, achieved, frame=frame if relative else "base", robot=robot,
        duration_s=duration_s, reference=reference, dry_run=dry_run, wait=wait, timeout_s=timeout_s,
    )


def main(argv=None):
    properties = SPEC["params"]["properties"]
    parser = _common.move_parser(SPEC, __doc__)
    parser.add_argument("--mode", choices=MODES, help=properties["mode"]["description"])
    parser.add_argument("--frame", choices=FRAMES, help=properties["frame"]["description"])
    parser.add_argument("--pose", nargs=7, type=float, metavar=("X", "Y", "Z", "QW", "QX", "QY", "QZ"),
                        help=properties["pose"]["description"])
    parser.add_argument("--xyz", nargs=3, type=float, metavar=("X", "Y", "Z"), help=properties["xyz"]["description"])
    parser.add_argument("--top-down", action="store_true", help=properties["top_down"]["description"])
    for name in ANGLES:
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=0.0, metavar="DEG",
                            help=properties[name]["description"])
    parser.add_argument("--free", choices=FREE_MODES, default="none", help=properties["free"]["description"])
    return _common.cli(SPEC, parser, lambda a: run(
        a.arm, mode=a.mode, frame=a.frame, pose=a.pose, xyz=a.xyz, top_down=a.top_down,
        roll_deg=a.roll_deg, pitch_deg=a.pitch_deg, yaw_deg=a.yaw_deg, free=a.free, robot=a.robot,
        duration_s=a.duration, reference=a.reference, dry_run=a.dry_run, wait=not a.no_wait, timeout_s=a.timeout,
    ), argv)


if __name__ == "__main__":
    sys.exit(main())
