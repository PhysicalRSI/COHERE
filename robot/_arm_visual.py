"""Arm meshes, forward poses and gripper volumes for rendering.

Adapted from fast-RUA and modified for COHERE.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from . import geometry as geo
from .collision import ArmModel, inverse, mul, pose_matrix

JAW_DEPTH = 0.03                  # how far up from fingertips "between the jaws" reaches (m)
_VISUAL_MODELS: dict[str, "_ArmVisualModel"] = {}


def _simplify(V, F, cell=0.003):
    """Vertex clustering on a cell-sized grid (fast ghost rendering, keeps shape to a few mm)."""
    if len(F) < 400:
        return np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int64)
    V, F = np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int64)
    key = np.floor(V / cell).astype(np.int64)
    _, idx, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    idx = idx.reshape(-1)
    W = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(W, idx, V)
    W /= counts[:, None]
    G = idx[F]
    G = G[(G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])]
    if not len(G):
        return W, np.zeros((0, 3), dtype=np.int64)
    _, first = np.unique(np.sort(G, axis=1), axis=0, return_index=True)
    return W, G[np.sort(first)]


def _octahedron():
    """Unit sphere approximation (8 faces, fast fallback when GLB files are absent)."""
    V = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    F = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
                  [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], dtype=np.int64)
    return V, F


def _spheres_mesh(spheres):
    """Build a lightweight triangle mesh from a link's collision spheres (fallback when GLB is unavailable)."""
    V0, F0 = _octahedron()
    Vs, Fs, off = [], [], 0
    for cx, cy, cz, r in spheres:
        Vs.append(V0 * float(r) + np.array([cx, cy, cz], dtype=np.float64))
        Fs.append(F0 + off)
        off += len(V0)
    if not Vs:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(Vs), np.concatenate(Fs)


class _ArmVisualModel:
    """Visual triangle meshes per link for a collision_<arm>.json arm type (GLB/STL when available, else spheres)."""

    def __init__(self, model_path: Path, cell: float = 0.003):
        self.path = Path(model_path)
        self.arm_model = ArmModel(self.path)
        raw = json.loads(self.path.read_text())
        self.links_raw = raw.get("links") or {}
        self.source = raw.get("source") or {}
        self.parts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._load_meshes(cell)
        self.finger_links = tuple(j[4] for j in self.arm_model.joints if j[0] == "prismatic")
        mounts = [name for name in ("gripper_base", "link6") if name in self.parts]
        self.gripper_links = tuple(dict.fromkeys([*mounts, *self.finger_links]))
        self.all_links = tuple(self.parts)

    def _load_meshes(self, cell: float):
        loaded = {}
        mesh_rel = self.source.get("mesh")
        root = Path(os.environ.get("COHERE_MESH_DIR") or self.path.parent / "meshes")
        glb = root / mesh_rel if mesh_rel else None
        if glb is not None and glb.is_file():
            try:
                import trimesh
                scene = trimesh.load(str(glb), force="scene")
                grouped: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
                for node in scene.graph.nodes_geometry:
                    T, gname = scene.graph[node]
                    link = scene.graph.transforms.parents[node]
                    geom = scene.geometry[gname]
                    V = trimesh.transform_points(np.asarray(geom.vertices, dtype=np.float64), T)
                    F = np.asarray(geom.faces, dtype=np.int64)
                    grouped.setdefault(link, []).append((V, F))
                for link, items in grouped.items():
                    Vs, Fs, off = [], [], 0
                    for V, F in items:
                        Vs.append(V)
                        Fs.append(F + off)
                        off += len(V)
                    loaded[link] = _simplify(np.concatenate(Vs), np.concatenate(Fs), cell)
                # ARX X5: sliding fingers come from link6.STL (x > 0.1, split by y sign; no networkx needed)
                fingers_rel = self.source.get("fingers")
                if fingers_rel and (root / fingers_rel).is_file():
                    stl = trimesh.load(str(root / fingers_rel), force="mesh")
                    V_all = np.asarray(stl.vertices, dtype=np.float64)
                    F_all = np.asarray(stl.faces, dtype=np.int64)
                    tri = V_all[F_all]
                    for link, sign in (("link7", 1.0), ("link8", -1.0)):
                        sel = (tri[:, :, 0].max(axis=1) > 0.1) & (tri[:, :, 1].mean(axis=1) * sign > 0)
                        if sel.any():
                            F_sub = F_all[sel]
                            uniq, inv = np.unique(F_sub, return_inverse=True)
                            loaded[link] = _simplify(V_all[uniq], inv.reshape(-1, 3), cell)
            except Exception:
                loaded = {}
        # Fill any link not loaded from GLB using its collision spheres
        for link, info in self.links_raw.items():
            if link not in loaded and info.get("spheres"):
                loaded[link] = _spheres_mesh(info["spheres"])
        self.parts = loaded

    def link_set(self, parts: str = "gripper") -> tuple[str, ...]:
        if parts == "fingers":
            return self.finger_links or self.gripper_links
        if parts == "gripper":
            return self.gripper_links or self.all_links
        if parts == "arm":
            return self.all_links
        raise ValueError(f"parts must be 'arm', 'gripper', or 'fingers' (got {parts!r})")

    def triangles(self, frames_world: dict[str, tuple], links) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World vertices (N x 3), faces (K x 3), and per-face ``is_finger`` bool mask."""
        Vs, Fs, is_f, off = [], [], [], 0
        finger_set = set(self.finger_links)
        for link in links:
            if link not in self.parts or link not in frames_world:
                continue
            V, F = self.parts[link]
            if not len(F):
                continue
            m = frames_world[link]
            R = np.array([[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]], dtype=np.float64)
            t = np.array([m[3], m[7], m[11]], dtype=np.float64)
            Vs.append(V @ R.T + t)
            Fs.append(F + off)
            is_f.append(np.full(len(F), link in finger_set, dtype=bool))
            off += len(V)
        if not Vs:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=bool)
        return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(is_f)


def _visual_model_for(robot: str, arm_model: ArmModel | None = None) -> _ArmVisualModel | None:
    model = arm_model or ArmModel.for_robot(robot)
    if model is None:
        return None
    chosen = model.path
    key = str(chosen.resolve())
    if key not in _VISUAL_MODELS:
        _VISUAL_MODELS[key] = _ArmVisualModel(chosen)
    return _VISUAL_MODELS[key]


def _mat34_to_np(m) -> np.ndarray:
    return np.asarray(geo.mat34_to_4x4(m), dtype=np.float64)


def _pose_to_arm_pose7(target, arm: str, layout: geo.RobotGeometry, target_frame: str | None) -> list[float]:
    """Normalize a 7-list TCP pose or 4x4 matrix into a 7-element arm-base TCP pose."""
    arr = np.asarray(target, dtype=np.float64)
    if arr.shape == (4, 4):
        m = tuple(float(v) for row in arr[:3] for v in row)
        frame = target_frame or "world"
        if frame == "world":
            return layout.world_to_arm_pose(arm, m)
        if frame in ("arm", arm):
            return geo.mat34_to_pose7(m)
        raise ValueError(f"unsupported target_frame {frame!r}")
    p = arr.reshape(-1).tolist()
    if len(p) != 7:
        raise ValueError(f"target must be a 7-element TCP pose [x,y,z,qw,qx,qy,qz] or 4x4 matrix (got shape {arr.shape})")
    frame = target_frame or "arm"
    if frame in ("arm", arm):
        return [float(v) for v in p]
    if frame == "world":
        return layout.world_to_arm_pose(arm, pose_matrix(p))
    raise ValueError(f"unsupported target_frame {frame!r}")


def _state_arms(state) -> dict:
    """Normalize obs / status / arms dict -> {side: {pose, joints, gripper}}."""
    if state is None:
        return {}
    if isinstance(state, dict) and "arms" in state and isinstance(state["arms"], dict):
        return state["arms"]
    return state if isinstance(state, dict) else {}


def _posed_arm(robot: str, layout: geo.RobotGeometry, state, arm: str, target=None, q=None,
               grip=None, width=None, parts: str = "gripper", target_frame: str | None = None) -> dict:
    """Pose ``arm``'s visual meshes in the world frame (at target via IK, at joints ``q``, or where it is now)."""
    vm = _visual_model_for(robot, layout.arm_model)
    if vm is None:
        raise ValueError(f"no arm model available for {robot!r}")
    model = vm.arm_model
    arms = _state_arms(state)
    arm_state = arms.get(arm) or {}
    q_now = arm_state.get("joints")
    tcp_now = arm_state.get("pose")
    if q_now is None and tcp_now is None and q is None and target is None:
        raise ValueError(f"ghost() needs {arm} arm state (joints or pose), q=, or target=")
    if q_now is None:
        q_now = [0.0] * 6
    if grip is None and width is not None:
        max_w = layout.gripper_max_width_m()
        grip = float(np.clip(float(width) / max(max_w, 1e-6), 0.0, 1.0))
    if grip is None:
        g_now = arm_state.get("gripper")
        grip = 1.0 if g_now is None else float(np.clip(g_now, 0.0, 1.0))
    else:
        grip = float(np.clip(float(grip), 0.0, 1.0))
    info = {"arm": arm, "ik_ok": True, "error_m": 0.0, "gripper": round(grip, 4)}
    if target is not None:
        goal_pose7 = _pose_to_arm_pose7(target, arm, layout, target_frame)
        q_goal, ok = model.solve(q_now, goal_pose7)
        if not ok:
            # Retry from mid-range joint seed when q_now is at a singularity (e.g. zero pose)
            mid = [0.5 * (lo + hi) for lo, hi in model.limits]
            q_alt, ok_alt = model.solve(mid, goal_pose7, iterations=80)
            if ok_alt:
                q_goal, ok = q_alt, True
        t_reached = model.tcp(q_goal)
        err_m = math.dist((t_reached[3], t_reached[7], t_reached[11]), goal_pose7[:3])
        info.update(ik_ok=bool(ok), error_m=round(err_m, 5))
        q_use = q_goal
        T_fix = None
    elif q is not None:
        q_use = [float(v) for v in q]
        T_fix = None
    else:
        q_use = [float(v) for v in q_now]
        # Anchor current-pose ghost to measured TCP (eliminates small encoder/gravity residual)
        T_fix = mul(pose_matrix(tcp_now), inverse(model.tcp(q_use))) if tcp_now is not None else None
    T_wb = layout.arm_base(arm)
    frames_base = model.frames(q_use, grip)
    if T_fix is not None:
        frames_base = {k: mul(T_fix, v) for k, v in frames_base.items()}
    frames_world = {k: mul(T_wb, v) for k, v in frames_base.items()}
    T_base_tcp = mul(T_fix, model.tcp(q_use)) if T_fix is not None else model.tcp(q_use)
    T_world_tcp = _mat34_to_np(mul(T_wb, T_base_tcp))
    V, F, is_finger = vm.triangles(frames_world, vm.link_set(parts))
    jaw_axis = _jaw_axis(vm, frames_world, T_world_tcp)
    jaw_box = _jaw_box(vm, frames_world, T_world_tcp, jaw_axis)
    info.update(q=[round(float(v), 4) for v in q_use], T=T_world_tcp,
                T_arm_pose=[round(float(v), 5) for v in geo.mat34_to_pose7(T_base_tcp)],
                jaw_axis=jaw_axis, jaw_box=jaw_box)
    return {"V": V, "F": F, "is_finger": is_finger, "info": info}


def _jaw_axis(vm: _ArmVisualModel, frames_world: dict, T_world_tcp: np.ndarray) -> np.ndarray | None:
    """Unit vector along the line the two fingers close on (world frame)."""
    if len(vm.finger_links) >= 2 and all(link in frames_world for link in vm.finger_links[:2]):
        # Use prismatic axis of first finger joint in its link frame
        for j in vm.arm_model.joints:
            if j[0] == "prismatic" and j[4] in frames_world:
                m = frames_world[j[4]]
                R = np.array([[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]], dtype=np.float64)
                axis = R @ np.asarray(j[2], dtype=np.float64)
                n = float(np.linalg.norm(axis))
                if n > 1e-9:
                    return axis / n
    # Fallback: TCP +x (aligned with finger opening on PiperX, Piper, and ARX X5)
    ax = T_world_tcp[:3, 0]
    n = float(np.linalg.norm(ax))
    return ax / n if n > 1e-9 else None


def _in_frame(P: np.ndarray, G: np.ndarray) -> np.ndarray:
    D = np.asarray(P, dtype=np.float64) - G[:3, 3]
    return np.stack([(D * G[:3, i]).sum(axis=1) for i in range(3)], axis=1)


def _jaw_box(vm: _ArmVisualModel, frames_world: dict, T_tcp: np.ndarray, jaw: np.ndarray | None):
    """3D box between the two finger pads (s: closing line, n: normal, a: approach, up to JAW_DEPTH from tips)."""
    if jaw is None or len(vm.finger_links) < 2:
        return None
    app = T_tcp[:3, 2] / np.linalg.norm(T_tcp[:3, 2])
    j = jaw - (jaw @ app) * app
    jn = float(np.linalg.norm(j))
    if jn < 1e-9:
        return None
    j /= jn
    G = np.eye(4)
    G[:3, 0], G[:3, 1], G[:3, 2], G[:3, 3] = j, np.cross(app, j), app, T_tcp[:3, 3]
    per = []
    for link in vm.finger_links[:2]:
        V, F, _ = vm.triangles(frames_world, (link,))
        if len(V):
            per.append(_in_frame(V, G))
    if len(per) != 2:
        return None
    tip = max(float(L[:, 2].max()) for L in per)
    a0 = tip - JAW_DEPTH
    per = [L[L[:, 2] >= a0] for L in per]
    if any(len(L) == 0 for L in per):
        return None
    A, B = sorted(per, key=lambda L: float(L[:, 0].mean()))
    return {"T": G, "s": [float(A[:, 0].max()), float(B[:, 0].min())],
            "n": [float(max(A[:, 1].min(), B[:, 1].min())), float(min(A[:, 1].max(), B[:, 1].max()))],
            "a": [float(a0), float(tip)]}


def _between(P: np.ndarray, box: dict):
    L = _in_frame(P, box["T"])
    ok = np.ones(len(L), dtype=bool)
    for i, k in enumerate("sna"):
        ok &= (L[:, i] > box[k][0]) & (L[:, i] < box[k][1])
    return ok, L


def _between_stats(L: np.ndarray, box: dict, unit: str = "points") -> dict:
    gap = box["s"][1] - box["s"][0]
    out = {"count": int(len(L)), "unit": unit, "gap_mm": round(1000 * gap, 1),
           "span_fraction": 0.0, "above_tips_mm": None}
    if len(L) and gap > 0:
        nb = max(1, int(np.ceil(gap / 0.002)))
        bins = np.clip(((L[:, 0] - box["s"][0]) / 0.002).astype(int), 0, nb - 1)
        out["span_fraction"] = round(len(np.unique(bins)) / nb, 2)
        up = 1000 * (box["a"][1] - L[:, 2])
        out["above_tips_mm"] = [round(float(up.min()), 1), round(float(up.max()), 1)]
    return out


_BOX_F = np.array([[0, 1, 3], [0, 3, 2], [4, 7, 5], [4, 6, 7], [0, 4, 5], [0, 5, 1],      # outward faces of corners
                   [2, 7, 6], [2, 3, 7], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])    # i = 4*x_hi + 2*y_hi + z_hi


def _wrist_cams_mesh(layout: geo.RobotGeometry, state) -> tuple[np.ndarray, np.ndarray]:
    """Transform the configured wrist-camera body boxes to world triangles."""
    arms = {s: a for s, a in _state_arms(state).items() if s in ("left", "right") and isinstance(a, dict)}
    Vs, Fs = [], []
    for cam, entry in layout.cameras.items():
        if not entry.get("body_boxes_m"):
            continue
        try:
            T, _ = layout.camera_pose(cam, joints={s: a.get("joints") for s, a in arms.items()},
                                   tcp_poses={s: a.get("pose") for s, a in arms.items()})
        except (ValueError, TypeError, IndexError):
            T = None
        if T is None:
            continue
        T = _mat34_to_np(T)
        for lo, hi in entry["body_boxes_m"]:
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            Fs.append(_BOX_F + 8 * len(Vs))
            Vs.append(corners @ T[:3, :3].T + T[:3, 3])
    if not Vs:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(Vs), np.concatenate(Fs)
