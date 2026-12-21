"""Pose math, limits, waypoint validation and interpolation for the session daemon (standard library only).

Every pose is ``[x, y, z, qw, qx, qy, qz]``: metres + a unit
wxyz quaternion, the arm's **TCP** in that arm's own base frame -- the same convention as the device's
``/state.tcp.<side>`` and ``POST /target`` ``mode: "eef"``.  Gripper 0 = closed, 1 = open.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import os
import re

SIDES = ("left", "right")
QUAT_TOLERANCE = 0.02
MAX_SPEED = 2.0                   # an action's ``speed`` factor on the linear / angular / joint speed caps: 0.1..this
CONTACT_SPEED_MPS = 0.01         # until_contact: TCP speed cap, so the device's contact guard stops the arm gently
ACTION_ID = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")


class RequestError(Exception):
    """An agent request the daemon refuses: HTTP ``status``, readable ``message``, optional stable ``code`` and
    ``detail`` (structured, e.g. the floor guard's verdict)."""

    def __init__(self, status, message, code=None, detail=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.detail = detail


def _env_float(name, default, low, high):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return float(default)
    value = float(raw)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name}={raw!r} must be within {low}..{high}")
    return value


@dataclass(frozen=True)
class Limits:
    default_hz: float = 10.0
    max_linear_mps: float = 0.20
    max_angular_dps: float = 40.0
    max_gripper_per_s: float = 1.0
    max_joint_rps: float = 1.0        # the predicted joints move at most this fast (rad/s); more -> extra frames
    workspace_m: float = 1.0          # |x|,|y|,|z| bound for a target in the arm base frame
    max_action_frames: int = 9000
    max_queue_frames: int = 18000
    max_waypoint_s: float = 300.0
    settle_m: float = 0.005           # completion: measured TCP within 5 mm ... (an arm given a pose)
    settle_deg: float = 3.0           # ... and 3 deg of the final target ...
    settle_gripper: float = 0.05      # ... and a commanded gripper within 0.05 or stalled on an object (a gripper
                                      # action is judged by its gripper alone),
    settle_timeout_s: float = 3.0     # or this long after the last frame (then "not settled")

    @classmethod
    def from_env(cls):
        return cls(
            default_hz=_env_float("COHERE_AGENT_DEFAULT_HZ", 10.0, 1.0, 30.0),
            max_linear_mps=_env_float("COHERE_AGENT_MAX_LINEAR_MPS", 0.20, 0.005, 0.5),
            max_angular_dps=_env_float("COHERE_AGENT_MAX_ANGULAR_DPS", 40.0, 1.0, 360.0),
            max_gripper_per_s=_env_float("COHERE_AGENT_MAX_GRIPPER_PER_S", 1.0, 0.05, 10.0),
            max_joint_rps=_env_float("COHERE_AGENT_MAX_JOINT_RPS", 1.0, 0.05, 3.0),
            workspace_m=_env_float("COHERE_AGENT_WORKSPACE_M", 1.0, 0.1, 3.0),
            settle_m=_env_float("COHERE_AGENT_SETTLE_M", 0.005, 0.0005, 0.1),
            settle_deg=_env_float("COHERE_AGENT_SETTLE_DEG", 3.0, 0.1, 45.0),
            settle_gripper=_env_float("COHERE_AGENT_SETTLE_GRIPPER", 0.05, 0.005, 1.0),
            settle_timeout_s=_env_float("COHERE_AGENT_SETTLE_TIMEOUT_S", 3.0, 0.0, 60.0),
        )

    def as_dict(self):
        return {"hz_min": 1.0, "hz_max": 30.0, "default_hz": self.default_hz,
                "max_linear_mps": self.max_linear_mps, "max_angular_dps": self.max_angular_dps,
                "max_gripper_per_s": self.max_gripper_per_s, "max_joint_rps": self.max_joint_rps,
                "workspace_m": self.workspace_m,
                "max_action_frames": self.max_action_frames, "max_queue_frames": self.max_queue_frames,
                "max_waypoint_s": self.max_waypoint_s, "quaternion_tolerance": QUAT_TOLERANCE, "speed_max": MAX_SPEED,
                "settle_m": self.settle_m, "settle_deg": self.settle_deg, "settle_gripper": self.settle_gripper,
                "settle_timeout_s": self.settle_timeout_s}


# -- small vector / quaternion math (wxyz) ---------------------------------------------------------------
def _norm(v):
    return math.sqrt(sum(x * x for x in v))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def unit(q):
    n = _norm(q)
    return [x / n for x in q]


def quat_angle(q0, q1):
    """Rotation angle in radians between two unit wxyz quaternions."""
    return 2.0 * math.acos(min(1.0, abs(_dot(q0, q1))))


def slerp(q0, q1, s):
    dot = _dot(q0, q1)
    if dot < 0.0:
        q1, dot = [-x for x in q1], -dot
    if dot > 0.9995:
        return unit([a + s * (b - a) for a, b in zip(q0, q1)])
    theta = math.acos(dot)
    k0, k1 = math.sin((1 - s) * theta), math.sin(s * theta)
    return unit([(k0 * a + k1 * b) / math.sin(theta) for a, b in zip(q0, q1)])


def matrix_to_quat(m):
    """3x3 rotation matrix (rows) -> unit wxyz quaternion with w >= 0."""
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = [0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s]
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2])
        q = [(m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s]
    elif m[1][1] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2])
        q = [(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1])
        q = [(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s]
    q = unit(q)
    return [-x for x in q] if q[0] < 0 else q


def rot6_to_quat(rot6):
    """Device ``rot6`` (first two columns of the rotation matrix, column-major) -> unit wxyz quaternion."""
    if not isinstance(rot6, (list, tuple)) or len(rot6) != 6:
        raise ValueError("rot6 must be 6 numbers")
    a, b = [float(v) for v in rot6[:3]], [float(v) for v in rot6[3:]]
    if not all(math.isfinite(v) for v in a + b):
        raise ValueError("rot6 must be finite")
    x = unit(a)                                     # Gram-Schmidt: robust to small numeric drift
    d = _dot(x, b)
    y = unit([bi - d * xi for bi, xi in zip(b, x)])
    z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]
    return matrix_to_quat([[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]])


def quat_to_rot6(q):
    """Unit wxyz quaternion -> rot6 (first two columns of the rotation matrix)."""
    w, x, y, z = unit(q)
    c0 = [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]
    c1 = [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)]
    return c0 + c1


def _grip(value, native=None):
    """Use the device's normalized opening. Unknown feedback stays unknown."""
    if value is None and isinstance(native, (list, tuple)) and native:
        value = native[0]
    return float(value) if type(value) in (int, float) and 0 <= value <= 1 else None


def state_grips(state):
    tcp, measured = state.get("tcp") or {}, state.get("state") or {}
    return {side: _grip((tcp.get(side) or {}).get("grip"), measured.get(side + "_ee_joint_state"))
            for side in SIDES}


def state_joints(state, ideal):
    """Both arms' six tracked or measured joint angles, or None for incomplete feedback."""
    source = state.get("ideal_joints") if ideal else {
        side: (state.get("state") or {}).get(side + "_arm_joint_state") for side in SIDES}
    if not isinstance(source, dict):
        return None
    out = {}
    for side in SIDES:
        q = source.get(side)
        if not isinstance(q, list) or len(q) != 6 or not all(type(v) in (int, float) and math.isfinite(v) for v in q):
            return None
        out[side] = [float(v) for v in q]
    return out


def state_tcp(state, side):
    return tcp_pose(state["tcp"][side], native=(state.get("state") or {}).get(side + "_ee_joint_state"))


def tcp_pose(entry, *, native=None):
    """``/state.tcp.<side>`` ({xyz_m, rot6, grip}) -> ([x,y,z,qw,qx,qy,qz], grip or None)."""
    xyz = [float(v) for v in entry["xyz_m"]]
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        raise ValueError("tcp xyz_m must be 3 finite numbers")
    return xyz + rot6_to_quat(entry["rot6"]), _grip(entry.get("grip"), native)


class Target:
    """One arm's absolute TCP target: position (3), unit wxyz quaternion (4), gripper 0..1."""

    __slots__ = ("pos", "quat", "grip")

    def __init__(self, pos, quat, grip):
        self.pos, self.quat, self.grip = [float(v) for v in pos], [float(v) for v in quat], float(grip)

    @classmethod
    def from_pose(cls, pose, grip):
        return cls(pose[:3], unit(pose[3:]), min(1.0, max(0.0, float(grip))))

    def copy(self):
        return Target(self.pos, self.quat, self.grip)

    def pose(self):
        return self.pos + self.quat

    def wire_pose(self):
        """Rounded for /target; the quaternion stays within the device's 1e-3 norm tolerance."""
        return [round(v, 6) for v in self.pos] + [round(v, 7) for v in unit(self.quat)]

    def as_dict(self):
        return {"pose": [round(v, 6) for v in self.pose()], "gripper": round(self.grip, 4)}


def blend(a, b, s):
    """The Target a fraction ``s`` of the way from Target ``a`` to ``b``: position linear, slerp, gripper linear."""
    return Target([p + s * (q - p) for p, q in zip(a.pos, b.pos)], slerp(a.quat, b.quat, s),
                  min(1.0, max(0.0, a.grip + s * (b.grip - a.grip))))


class Frame:
    __slots__ = ("action_id", "hz", "targets", "arms", "grippers", "index", "waypoint", "joints")

    def __init__(self, action_id, hz, targets, arms, grippers, index, waypoint=None, joints=None):
        self.action_id, self.hz, self.targets, self.arms, self.index = action_id, hz, targets, arms, index
        self.grippers = grippers          # arms whose gripper this action commands
        self.waypoint = waypoint          # index of the waypoint this frame belongs to
        self.joints = joints              # {side: 6 joints} the device is expected to solve for it, or None


def residual(target, pose, grip):
    """(position error m, rotation error deg, gripper error or None) of a measured pose vs a Target."""
    linear = _norm([a - b for a, b in zip(target.pos, pose[:3])])
    angular = math.degrees(quat_angle(target.quat, unit(pose[3:])))
    return linear, angular, None if grip is None else abs(target.grip - grip)


# -- waypoint validation and interpolation ---------------------------------------------------------------
def parse_waypoint(index, waypoint, limits):
    where = f"waypoint {index}"
    if not isinstance(waypoint, dict):
        raise RequestError(400, f"{where} must be an object")
    unknown = set(waypoint) - {"left", "right", "duration_s"}
    if unknown:
        raise RequestError(400, f"{where}: unknown field(s) {', '.join(sorted(unknown))} "
                                "(expected left / right / duration_s)")
    result = {"duration_s": None}
    duration = waypoint.get("duration_s")
    if duration is not None:
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) \
                or not 0 <= duration <= limits.max_waypoint_s:
            raise RequestError(400, f"{where}: duration_s must be within 0..{limits.max_waypoint_s:g}")
        result["duration_s"] = float(duration)
    arms = 0
    for side in SIDES:
        arm = waypoint.get(side)
        if arm is None:
            continue
        if not isinstance(arm, dict):
            raise RequestError(400, f"{where}.{side} must be an object with pose and/or gripper")
        unknown = set(arm) - {"pose", "gripper"}
        if unknown:
            raise RequestError(400, f"{where}.{side}: unknown field(s) {', '.join(sorted(unknown))}")
        entry = {}
        if arm.get("pose") is not None:
            pose = arm["pose"]
            if (not isinstance(pose, list) or len(pose) != 7
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pose)):
                raise RequestError(400, f"{where}.{side}.pose must be 7 numbers [x,y,z,qw,qx,qy,qz]")
            pose = [float(v) for v in pose]
            if not all(math.isfinite(v) for v in pose):
                raise RequestError(400, f"{where}.{side}.pose must be finite")
            if any(abs(v) > limits.workspace_m for v in pose[:3]):
                raise RequestError(400, f"{where}.{side}.pose position {[round(v, 4) for v in pose[:3]]} is "
                                        f"outside ±{limits.workspace_m:g} m of the arm base (metres, not mm?)")
            norm = _norm(pose[3:])
            if abs(norm - 1.0) > QUAT_TOLERANCE:
                raise RequestError(400, f"{where}.{side}.pose quaternion norm {norm:.4f} is not 1 "
                                        f"(±{QUAT_TOLERANCE}); order is wxyz")
            entry["pos"], entry["quat"] = pose[:3], [v / norm for v in pose[3:]]
        if arm.get("gripper") is not None:
            grip = arm["gripper"]
            if isinstance(grip, bool) or not isinstance(grip, (int, float)) or not math.isfinite(grip) \
                    or not 0 <= grip <= 1:
                raise RequestError(400, f"{where}.{side}.gripper must be within 0..1 (0 closed, 1 open)")
            entry["grip"] = float(grip)
        if not entry:
            raise RequestError(400, f"{where}.{side} needs pose and/or gripper")
        result[side] = entry
        arms += 1
    if not arms and result["duration_s"] is None:
        raise RequestError(400, f"{where} has no arm target (a pure pause needs duration_s)")
    return result


def parse_action(body, limits):
    """POST /action body -> (hz, parsed waypoints, id or None, replace); RequestError(400) on bad input."""
    if not isinstance(body, dict):
        raise RequestError(400, "request body must be a JSON object")
    unknown = set(body) - {"id", "hz", "waypoints", "replace", "speed", "until_contact"}
    if unknown:
        raise RequestError(400, f"unknown action field(s): {', '.join(sorted(unknown))}")
    if "until_contact" in body and not isinstance(body["until_contact"], bool):
        raise RequestError(400, "until_contact must be true or false")
    hz = body.get("hz")
    hz = limits.default_hz if hz is None else hz
    if isinstance(hz, bool) or not isinstance(hz, (int, float)) or not math.isfinite(hz) or not 1 <= hz <= 30:
        raise RequestError(400, "hz must be a number within 1..30")
    waypoints = body.get("waypoints")
    if not isinstance(waypoints, list) or not 1 <= len(waypoints) <= 1000:
        raise RequestError(400, "waypoints must be a list of 1..1000 waypoint objects")
    parsed = [parse_waypoint(index, wp, limits) for index, wp in enumerate(waypoints)]
    if body.get("until_contact"):     # it skips the floor check and lowers the fence floor: one arm, pose targets only
        sides = {side for wp in parsed for side in SIDES if side in wp}
        if len(sides) != 1 or any("pos" not in wp[s] or "grip" in wp[s] for wp in parsed for s in sides if s in wp):
            raise RequestError(400, "until_contact needs pose targets of exactly one arm (no gripper)")
    action_id = body.get("id")
    if action_id is not None and (not isinstance(action_id, str) or not ACTION_ID.match(action_id)):
        raise RequestError(400, "id must be 1..64 characters of [A-Za-z0-9._:-]")
    return float(hz), parsed, action_id, bool(body.get("replace"))


def action_limits(body, limits):
    """The limits of one POST /action: its ``speed`` (0.1..MAX_SPEED, default 1) scales the linear, angular and joint
    speed caps (not the gripper's); ``until_contact`` caps the linear speed at CONTACT_SPEED_MPS (a faster action is
    stretched); RequestError(400) on a bad value."""
    speed = body.get("speed", 1.0)
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not 0.1 <= speed <= MAX_SPEED:
        raise RequestError(400, f"speed must be a number within 0.1..{MAX_SPEED:g}")
    if speed != 1.0:
        limits = replace(limits, max_linear_mps=limits.max_linear_mps * speed,
                         max_angular_dps=limits.max_angular_dps * speed, max_joint_rps=limits.max_joint_rps * speed)
    if body.get("until_contact"):
        limits = replace(limits, max_linear_mps=min(limits.max_linear_mps, CONTACT_SPEED_MPS))
    return limits


def interpolate(action_id, base, waypoints, hz, limits):
    """Waypoints -> frames from ``base`` ({side: Target}): xyz linear, slerp, gripper linear, speed-capped.

    -> (frames, stretched, planned duration s, moved arms, gripper arms).  Every frame carries both arms' targets;
    ``arms`` lists the arms this action moves (the ones /target is sent for), ``grippers`` the arms whose gripper
    a waypoint sets.  A pure pause yields frames with no arms.
    """
    arms = tuple(side for side in SIDES if any(wp.get(side) for wp in waypoints))
    grippers = tuple(side for side in SIDES if any("grip" in (wp.get(side) or {}) for wp in waypoints))
    frames, stretched, total = [], [], 0.0
    previous = {side: base[side].copy() for side in SIDES}
    for index, waypoint in enumerate(waypoints):
        goal = {side: t.copy() for side, t in previous.items()}
        for side in SIDES:
            entry = waypoint.get(side)
            if not entry:
                continue
            if "pos" in entry:
                goal[side].pos = list(entry["pos"])
                quat = list(entry["quat"])
                if _dot(quat, previous[side].quat) < 0:
                    quat = [-x for x in quat]          # same hemisphere: shortest slerp, continuous sign
                goal[side].quat = quat
            if "grip" in entry:
                goal[side].grip = entry["grip"]
        linear = max(_norm([a - b for a, b in zip(goal[s].pos, previous[s].pos)]) for s in SIDES)
        angular = max(math.degrees(quat_angle(goal[s].quat, previous[s].quat)) for s in SIDES)
        grip = max(abs(goal[s].grip - previous[s].grip) for s in SIDES)
        minimum = max(linear / limits.max_linear_mps, angular / limits.max_angular_dps,
                      grip / limits.max_gripper_per_s)
        requested = waypoint["duration_s"]
        duration = minimum if requested is None else max(requested, minimum)
        if requested is not None and duration > requested + 1e-9:
            stretched.append({"waypoint": index, "requested_s": round(requested, 3), "used_s": round(duration, 3),
                              "reason": f"speed caps: {linear:.3f} m, {angular:.1f} deg, gripper {grip:.2f}"})
        count = max(1, int(math.ceil(duration * hz - 1e-9)))
        for k in range(1, count + 1):
            targets = {side: blend(previous[side], goal[side], k / count) for side in SIDES}
            frames.append(Frame(action_id, hz, targets, arms, grippers, len(frames), index))
        total += count / hz
        previous = goal
    return frames, stretched, total, arms, grippers
