"""Translate one TCP at a limited speed until the target or a contact stop.

Use a nonzero displacement in metres along the forward, left and up axes of
the selected frame. Orientation and gripper opening stay unchanged.
"""
import sys
from pathlib import Path

if __package__ in (None, ""):                       # run as a script: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import _common  # noqa: E402

SPEC = {"name": "touch", "version": 1, "tier": "primitive", "origin": "seed", "moves_robot": True,
        "description": (
            "Translate one TCP by xyz in metres at limited speed. Keep its orientation and gripper opening. "
            "A CONTACT stop sets contact=true. Reaching the target sets contact=false."),
        "params": {"type": "object", "required": ["arm", "frame", "xyz"], "additionalProperties": False,
                   "properties": {
                       "arm": _common.MOVE_PARAMS["arm"],
                       "frame": {"type": "string", "enum": list(_common.FRAME_AXES),
                                 "description": "the forward / left / up axes of xyz: base = the arm's base x / y / z; "
                                                "tool = the TCP's own at the reference pose: TCP +z (along the "
                                                "fingers) / +x / +y"},
                       "xyz": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"},
                               "description": "displacement [dx, dy, dz] metres along frame's forward / left / up, "
                                              f"norm <= {_common.MAX_TRANSLATION_M:g}"},
                       **{k: v for k, v in _common.MOVE_PARAMS.items() if k != "arm"}}}}


def run(arm, *, xyz=None, frame=None, robot=None, duration_s=None, reference="commanded", dry_run=False, wait=True,
        timeout_s=None):
    """Move ``arm``'s TCP by ``xyz`` along ``frame`` until contact. -> result dict with ``contact`` (never raises)."""
    step = []

    def prepare():
        step[:] = _common.relative_xyz(frame, xyz, "touch")
        if not any(step):
            raise _common.SkillError("all components are 0: give a nonzero xyz [dx, dy, dz]")
        return {"frame": frame, "xyz": _common.rounded(step)}

    def plan(ref_pose):
        target, base_step = _common.relative_target(ref_pose, frame, step)
        return target, {"translation_base_m": _common.rounded(base_step)}

    def achieved(ref_pose, after):
        return {**_common.pose_change(ref_pose, after),
                "delta_xyz_m": _common.rounded(_common.relative_change(frame, ref_pose, after)[0], 5)}

    return _common.move_tcp(SPEC, arm, prepare, plan, achieved, frame=frame, robot=robot, duration_s=duration_s,
                            reference=reference, dry_run=dry_run, wait=wait, timeout_s=timeout_s, until_contact=True)


def main(argv=None):
    parser = _common.move_parser(SPEC, __doc__)
    properties = SPEC["params"]["properties"]
    parser.add_argument("--frame", choices=tuple(_common.FRAME_AXES), help=properties["frame"]["description"])
    parser.add_argument("--xyz", nargs=3, type=float, metavar=("DX", "DY", "DZ"), help=properties["xyz"]["description"])
    return _common.cli(SPEC, parser, lambda a: run(
        a.arm, xyz=a.xyz, frame=a.frame, robot=a.robot, duration_s=a.duration, reference=a.reference,
        dry_run=a.dry_run, wait=not a.no_wait, timeout_s=a.timeout), argv)


if __name__ == "__main__":
    sys.exit(main())
