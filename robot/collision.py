"""Six-axis forward and inverse kinematics with per-link collision spheres.
An arm configuration is ``(joints, grip)``: the 6 joint angles in radians (raw device joints = URDF q) and the
gripper opening 0..1 (fingers at ``grip * open_m``).  Matrices are row-major 3x4 tuples (rotation | translation).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .backend import arm_type


MODEL_FILE = Path(__file__).with_name("collision_piper_x.json")
ROT_WEIGHT_M = 0.1              # IK: 1 rad of orientation error weighs like 0.1 m of position error
IK_DAMPING = 0.005
IK_TOL_M, IK_TOL_RAD = 2e-4, 2e-3
IDENTITY = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
DEFAULT_FLOOR_LINKS = ("link2", "link3", "link4", "link5", "link6", "gripper_base", "link7", "link8")


def mul(a, b):
    return (a[0] * b[0] + a[1] * b[4] + a[2] * b[8], a[0] * b[1] + a[1] * b[5] + a[2] * b[9],
            a[0] * b[2] + a[1] * b[6] + a[2] * b[10], a[0] * b[3] + a[1] * b[7] + a[2] * b[11] + a[3],
            a[4] * b[0] + a[5] * b[4] + a[6] * b[8], a[4] * b[1] + a[5] * b[5] + a[6] * b[9],
            a[4] * b[2] + a[5] * b[6] + a[6] * b[10], a[4] * b[3] + a[5] * b[7] + a[6] * b[11] + a[7],
            a[8] * b[0] + a[9] * b[4] + a[10] * b[8], a[8] * b[1] + a[9] * b[5] + a[10] * b[9],
            a[8] * b[2] + a[9] * b[6] + a[10] * b[10], a[8] * b[3] + a[9] * b[7] + a[10] * b[11] + a[11])


def inverse(m):
    r = (m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10])
    t = [-(r[3 * i] * m[3] + r[3 * i + 1] * m[7] + r[3 * i + 2] * m[11]) for i in range(3)]
    return (r[0], r[1], r[2], t[0], r[3], r[4], r[5], t[1], r[6], r[7], r[8], t[2])


def _apply(m, x, y, z):
    return (m[0] * x + m[1] * y + m[2] * z + m[3], m[4] * x + m[5] * y + m[6] * z + m[7],
            m[8] * x + m[9] * y + m[10] * z + m[11])


def origin(xyz, rpy):
    """URDF <origin xyz rpy>: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp = math.cos(rpy[0]), math.sin(rpy[0]), math.cos(rpy[1]), math.sin(rpy[1])
    cy, sy = math.cos(rpy[2]), math.sin(rpy[2])
    return (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, xyz[0],
            sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, xyz[1],
            -sp, cp * sr, cp * cr, xyz[2])


def rotation(axis, angle):
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    t = 1 - c
    return (t * x * x + c, t * x * y - s * z, t * x * z + s * y, 0.0,
            t * x * y + s * z, t * y * y + c, t * y * z - s * x, 0.0,
            t * x * z - s * y, t * y * z + s * x, t * z * z + c, 0.0)


def pose_matrix(pose):
    """[x, y, z, qw, qx, qy, qz] -> 3x4."""
    x, y, z = pose[:3]
    n = math.sqrt(sum(v * v for v in pose[3:]))
    w, a, b, c = (v / n for v in pose[3:])
    return (1 - 2 * (b * b + c * c), 2 * (a * b - w * c), 2 * (a * c + w * b), x,
            2 * (a * b + w * c), 1 - 2 * (a * a + c * c), 2 * (b * c - w * a), y,
            2 * (a * c - w * b), 2 * (b * c + w * a), 1 - 2 * (a * a + b * b), z)


def rotvec(m):
    """Rotation vector of the rotation part of m."""
    v = ((m[9] - m[6]) / 2, (m[2] - m[8]) / 2, (m[4] - m[1]) / 2)
    s, c = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2), (m[0] + m[5] + m[10] - 1) / 2
    angle = math.atan2(s, c)
    if s > 1e-9:
        return tuple(x * angle / s for x in v)
    if c > 0:
        return v
    d = [math.sqrt(max(0.0, (m[5 * i] + 1) / 2)) for i in range(3)]   # angle pi: axis from the diagonal
    k = max(range(3), key=lambda i: d[i])
    off = {(0, 1): m[1], (0, 2): m[2], (1, 2): m[6]}
    axis = [d[i] if i == k else off[tuple(sorted((i, k)))] / (2 * d[k]) for i in range(3)]
    return tuple(math.pi * a for a in axis)


def solve6(a, b):
    """Solve the 6x6 system a x = b (Gaussian elimination, partial pivoting)."""
    m = [list(row) + [v] for row, v in zip(a, b)]
    for i in range(6):
        p = max(range(i, 6), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        for r in range(i + 1, 6):
            f = m[r][i] / m[i][i]
            for c in range(i, 7):
                m[r][c] -= f * m[i][c]
    x = [0.0] * 6
    for i in range(5, -1, -1):
        x[i] = (m[i][6] - sum(m[i][c] * x[c] for c in range(i + 1, 6))) / m[i][i]
    return x


class ArmModel:
    def __init__(self, path=MODEL_FILE):
        self.path = Path(path)
        model = json.loads(self.path.read_text())
        self.joints = []
        for j in model["chain"]:
            n = math.sqrt(sum(v * v for v in j["axis"]))
            self.joints.append((j["type"], origin(j["xyz"], j["rpy"]), tuple(v / n for v in j["axis"]),
                                j["parent"], j["child"], j.get("limit"), j.get("open_m")))
        self.revolute = [j for j in self.joints if j[0] == "revolute"]
        self.limits = [j[5] for j in self.revolute]
        n2t = model["native_to_tcp"]
        self.native_to_tcp = tuple(n2t[0] + n2t[1] + n2t[2])
        self.tcp_to_native = inverse(self.native_to_tcp)
        self.links = {}
        for link_name, spec in (model.get("links") or {}).items():
            inflation_m = float(spec.get("inflation_m", 0.0))
            spheres = tuple((float(sx), float(sy), float(sz), float(sr))
                            for sx, sy, sz, sr in (spec.get("spheres") or ()))
            self.links[link_name] = {"inflation_m": inflation_m, "spheres": spheres,
                                     "bound": tuple(float(v) for v in spec.get("bound") or (0.0, 0.0, 0.0, math.inf))}

    @classmethod
    def for_robot(cls, robot):
        """Select geometry by explicit arm type. Device names never imply geometry."""
        arm = arm_type(robot)
        return cls(MODEL_FILE.with_name(f"collision_{arm}.json")) if arm else None

    # -- kinematics ------------------------------------------------------------------------------------------
    def frames(self, joints, grip=1.0):
        """{link: 3x4 in the arm base frame} of every link."""
        out, k = {"base_link": IDENTITY}, 0
        for kind, offset, axis, parent, child, _, open_m in self.joints:
            t = mul(out[parent], offset)
            if kind == "revolute":
                t = mul(t, rotation(axis, joints[k]))
                k += 1
            elif kind == "prismatic":
                d = min(1.0, max(0.0, grip)) * open_m
                t = mul(t, (1.0, 0.0, 0.0, axis[0] * d, 0.0, 1.0, 0.0, axis[1] * d, 0.0, 0.0, 1.0, axis[2] * d))
            out[child] = t
        return out

    def _flange(self, joints):
        """link6 3x4 and the revolute joints' (origin, world axis) for the geometric Jacobian."""
        t, axes = IDENTITY, []
        for (kind, offset, axis, *_), q in zip(self.revolute, joints):
            t = mul(t, offset)
            axes.append(((t[3], t[7], t[11]), (t[0] * axis[0] + t[1] * axis[1] + t[2] * axis[2],
                                                t[4] * axis[0] + t[5] * axis[1] + t[6] * axis[2],
                                                t[8] * axis[0] + t[9] * axis[1] + t[10] * axis[2])))
            t = mul(t, rotation(axis, q))
        return t, axes

    def tcp(self, joints):
        return mul(self._flange(joints)[0], self.native_to_tcp)

    def singularity(self, joints):
        """(degrees between the j4 and j6 axes: 0 = wrist singularity, metres from the wrist centre -- the point of
        the j5 axis closest to the j6 axis -- to the j1 axis: 0 = shoulder singularity)."""
        _, axes = self._flange(joints)
        (o1, z1), (_, z4), (o5, z5), (o6, z6) = axes[0], axes[3], axes[4], axes[5]
        dot = lambda a, b: a[0] * b[0] + a[1] * b[1] + a[2] * b[2]             # noqa: E731
        b = dot(z5, z6)
        w = [p - q for p, q in zip(o5, o6)]
        t = (b * dot(z6, w) - dot(z5, w)) / (1 - b * b) if 1 - b * b > 1e-9 else 0.0
        v = [p + t * z - o for p, z, o in zip(o5, z5, o1)]
        along = dot(v, z1)
        return (math.degrees(math.acos(min(1.0, abs(dot(z4, z6))))),
                math.sqrt(max(0.0, dot(v, v) - along * along)))

    def lowest_z(self, joints, grip=1.0, base_to_world=IDENTITY, links=None, deflate=True):
        """Lowest world z (m) over ``links`` (excluding ``base_link`` / ``link1`` by default) -> (min_z, link_name)."""
        frames = self.frames(joints, grip)
        target_links = DEFAULT_FLOOR_LINKS if links is None else links
        min_z, worst_link = math.inf, ""
        for lname in target_links:
            spec = self.links.get(lname)
            frame = frames.get(lname)
            if spec is None or frame is None:
                continue
            tf = mul(base_to_world, frame)
            m8, m9, m10, m11 = tf[8], tf[9], tf[10], tf[11]
            inflation = spec["inflation_m"] if deflate else 0.0
            for sx, sy, sz, sr in spec["spheres"]:
                r_eff = max(0.0, sr - inflation)
                z = m8 * sx + m9 * sy + m10 * sz + m11 - r_eff
                if z < min_z:
                    min_z, worst_link = z, lname
        return min_z, worst_link

    def clearance(self, left, right, mounts, below=math.inf):
        """Smallest surface distance (m, negative = overlap) between the two arms' sphere models, and the closest
        (left link, right link). left / right: (joints, grip); mounts: {side: 3x4 base pose}.
        ``below``: only distances under it are resolved; when none is, the result is (below, None)."""
        def placed(joints, grip, mount):
            out = []
            for link, frame in self.frames(joints, grip).items():
                spec = self.links.get(link)
                if spec is None:
                    continue
                world = mul(mount, frame)
                bx, by, bz, br = spec["bound"]
                out.append((link, world, _apply(world, bx, by, bz) + (br,), spec["spheres"]))
            return out
        a, b = placed(*left, mounts["left"]), placed(*right, mounts["right"])
        pairs = sorted((math.dist(p[2][:3], q[2][:3]) - p[2][3] - q[2][3], i, j)
                       for i, p in enumerate(a) for j, q in enumerate(b))
        best, closest, worlds = below, None, {}
        for lower, i, j in pairs:
            if lower >= best:
                break
            for key, (link, world, _, spheres) in (("a", i), a[i]), (("b", j), b[j]):
                if key not in worlds:
                    worlds[key] = [_apply(world, x, y, z) + (r,) for x, y, z, r in spheres]
            bound = b[j][2]
            for x, y, z, r in worlds[("a", i)]:
                if math.dist((x, y, z), bound[:3]) - r - bound[3] >= best:
                    continue
                for u, v, w, t in worlds[("b", j)]:
                    d = math.dist((x, y, z), (u, v, w)) - r - t
                    if d < best:
                        best, closest = d, (a[i][0], b[j][0])
        return best, closest

    def solve(self, seed, pose, iterations=50):
        """Damped least squares from ``seed`` to the TCP ``pose`` [x,y,z,qw,qx,qy,qz] (arm base frame), joint
        limits clamped -> (joints, converged)."""
        goal = mul(pose_matrix(pose), self.tcp_to_native)
        q = list(seed)
        for _ in range(iterations):
            t, axes = self._flange(q)
            ep = (goal[3] - t[3], goal[7] - t[7], goal[11] - t[11])
            er = rotvec(mul(goal, inverse(t)))
            if math.hypot(*ep) < IK_TOL_M and math.hypot(*er) < IK_TOL_RAD:
                return q, True
            e = list(ep) + [ROT_WEIGHT_M * v for v in er]
            cols = []
            for (o, z) in axes:
                r = (t[3] - o[0], t[7] - o[1], t[11] - o[2])
                cols.append((z[1] * r[2] - z[2] * r[1], z[2] * r[0] - z[0] * r[2], z[0] * r[1] - z[1] * r[0],
                             ROT_WEIGHT_M * z[0], ROT_WEIGHT_M * z[1], ROT_WEIGHT_M * z[2]))
            jjt = [[sum(c[i] * c[k] for c in cols) + (IK_DAMPING ** 2 if i == k else 0.0) for k in range(6)]
                   for i in range(6)]
            y = solve6(jjt, e)
            q = [min(hi, max(lo, v + sum(c[i] * y[i] for i in range(6))))
                 for v, c, (lo, hi) in zip(q, cols, self.limits)]
        t = self.tcp(q)
        goal_tcp = pose_matrix(pose)
        return q, (math.dist((t[3], t[7], t[11]), (goal_tcp[3], goal_tcp[7], goal_tcp[11])) < IK_TOL_M
                   and math.hypot(*rotvec(mul(goal_tcp, inverse(t)))) < IK_TOL_RAD)
