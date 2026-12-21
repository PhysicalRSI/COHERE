"""Rigid transforms and workspace dimensions supplied by the robot backend."""
from __future__ import annotations

import math

from .backend import RobotError, geometry_input
from .collision import ArmModel, inverse, mul, pose_matrix
from .motion import SIDES, matrix_to_quat

WRIST_ARM = {f"cam_{side}_wrist": side for side in SIDES}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _transform(rows, label):
    """Validate a rigid 3x4 or homogeneous 4x4 transform in metres."""
    if len(rows) not in (3, 4) or any(len(row) != 4 or not all(map(_number, row)) for row in rows):
        raise ValueError(f"{label} requires a finite 3x4 or 4x4 matrix")
    if len(rows) == 4 and tuple(rows[3]) != (0, 0, 0, 1):
        raise ValueError(f"{label} has an invalid homogeneous row")
    m = tuple(v for row in rows[:3] for v in row)
    r00, r01, r02, _, r10, r11, r12, _, r20, r21, r22, _ = m
    cols = ((r00, r10, r20), (r01, r11, r21), (r02, r12, r22))
    for i in range(3):
        for j in range(3):
            dot = sum(a * b for a, b in zip(cols[i], cols[j]))
            target = 1.0 if i == j else 0.0
            if abs(dot - target) > 1e-2:
                raise ValueError(f"{label}: rotation is not orthonormal (col {i}·col {j} = {dot:.4f})")
    det = (r00 * (r11 * r22 - r12 * r21) - r01 * (r10 * r22 - r12 * r20) + r02 * (r10 * r21 - r11 * r20))
    if abs(det - 1.0) > 1e-2:
        raise ValueError(f"{label}: rotation determinant is {det:.4f} (expected +1, right-handed)")
    return tuple(float(v) for v in m)


def mat34_to_4x4(m):
    """3x4 row-major tuple -> nested 4x4 list of floats."""
    return [[m[0], m[1], m[2], m[3]], [m[4], m[5], m[6], m[7]],
            [m[8], m[9], m[10], m[11]], [0.0, 0.0, 0.0, 1.0]]


def mat34_to_pose7(m):
    """3x4 row-major tuple -> [x, y, z, qw, qx, qy, qz]."""
    q = matrix_to_quat(((m[0], m[1], m[2]), (m[4], m[5], m[6]), (m[8], m[9], m[10])))
    return [m[3], m[7], m[11], *q]


def transform_point(m, p):
    """Apply 3x4 row-major transform ``m`` to 3D point ``p`` -> [x, y, z]."""
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    return [m[0] * x + m[1] * y + m[2] * z + m[3],
            m[4] * x + m[5] * y + m[6] * z + m[7],
            m[8] * x + m[9] * y + m[10] * z + m[11]]


def _bounds(intervals):
    if len(intervals) != 3 or any(not _number(a) or not _number(b) or a >= b for a, b in intervals):
        raise ValueError("Expected increasing x, y and z bounds in metres")
    return tuple(tuple(pair) for pair in intervals)


def frame_intrinsics(metadata):
    """Use the device's projection data only when it describes a valid image."""
    intr = metadata.get("intrinsics") if isinstance(metadata, dict) else None
    if not isinstance(intr, dict):
        return None
    if any(not _number(intr.get(k)) for k in ("fx", "fy", "cx", "cy")) or min(intr["fx"], intr["fy"]) <= 0:
        return None
    if any(type(intr.get(k)) is not int or intr[k] <= 0 for k in ("width", "height")):
        return None
    dist = intr.get("dist_coeffs")
    if dist is not None and (not isinstance(dist, list) or len(dist) not in (0, 4, 5, 8) or not all(map(_number, dist))):
        return None
    return intr


class RobotGeometry:
    """Known device dimensions. Coordinates map from the named frame into the world."""

    def __init__(self, robot, data, arm_model):
        self.robot = robot
        self.arm_model = arm_model
        self.arm_bases = {s: _transform(data["arm_bases"][s], s) for s in SIDES}
        self.arm_bases_inv = {s: inverse(m) for s, m in self.arm_bases.items()}
        self.table_z = data["table"]["z_m"]
        self._box = _bounds(data["table"]["box"])
        if not _number(self.table_z) or not self._box[2][0] <= self.table_z < self._box[2][1]:
            raise ValueError("table.z_m must lie within the workspace below its upper boundary")
        cameras = data["cameras"]
        self.cameras = {}
        if cameras.get("cam_head") is not None:
            self.cameras["cam_head"] = {"T": _transform(cameras["cam_head"]["world_from_camera"], "cam_head")}
        for name, side in WRIST_ARM.items():
            spec = cameras[name]  # An explicit null means this arm has no camera.
            if spec is None:
                continue
            radius = spec["radius_m"]
            if not _number(radius) or radius <= 0:
                raise ValueError(f"{name} requires a positive enclosure radius")
            boxes = spec.get("body_boxes_m", [])
            for lo, hi in boxes:
                if len(lo) != 3 or len(hi) != 3:
                    raise ValueError(f"{name} requires 3D enclosure corners")
                bounds = _bounds(list(zip(lo, hi)))
                radius = max(radius, math.hypot(*(max(abs(a), abs(b)) for a, b in bounds)))
            self.cameras[name] = {"arm": side, "T": _transform(spec["tcp_from_camera"], name),
                                  "radius_m": radius, "body_boxes_m": boxes}

    def arm_base(self, arm):
        return self.arm_bases[arm]

    def arm_to_world_point(self, arm, xyz):
        return transform_point(self.arm_base(arm), xyz)

    def world_to_arm_pose(self, arm, T_world_tcp):
        return mat34_to_pose7(mul(self.arm_bases_inv[arm], T_world_tcp))

    def table_box(self):
        return self._box

    def gripper_max_width_m(self):
        width = sum(abs(j[6]) for j in self.arm_model.joints if j[0] == "prismatic" and j[6])
        if not width:
            raise RobotError(0, "Missing gripper travel", "GEOMETRY_UNAVAILABLE")
        return round(width, 4)

    def camera_pose(self, name, *, joints=None, tcp_poses=None):
        """Return the optical-to-world transform or a reason that projection is unavailable."""
        camera = self.cameras.get(name)
        if camera is None:
            return None, f"No transform for {name}"
        if name == "cam_head":
            return camera["T"], None
        side = camera["arm"]
        pose, q = (tcp_poses or {}).get(side), (joints or {}).get(side)
        if pose is not None and len(pose) == 7 and all(map(_number, pose)) and abs(math.hypot(*pose[3:]) - 1) < 0.001:
            base_from_tcp = pose_matrix(pose)
        elif q is not None and len(q) == 6 and all(map(_number, q)):
            base_from_tcp = self.arm_model.tcp(q)
        else:
            return None, f"Missing {side} arm pose or joints for {name}"
        return mul(mul(self.arm_base(side), base_from_tcp), camera["T"]), None


def for_robot(robot, arm_model=None):
    model = arm_model or ArmModel.for_robot(robot)
    if model is None:
        raise RobotError(0, f"No arm geometry configured for {robot!r}", "GEOMETRY_UNAVAILABLE")
    try:
        return RobotGeometry(robot, geometry_input(robot), model)
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as error:
        raise RobotError(0, f"Invalid or missing geometry for {robot!r}: {error}", "GEOMETRY_UNAVAILABLE") from None
