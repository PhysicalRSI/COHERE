"""3D perception and verification. Adapted from fast-RUA and modified for COHERE.

Draw on RGB-D camera frames in world (or arm-base) coordinates, render a robot arm's real meshes where a
move would put it (checked against camera depth for occlusion/collision and between-the-jaws content), and fuse
multiple cameras into virtual 3D cross-section views around a grasp target.

    from robot import rgbd, viz
    frames = rgbd.grab("arm_pair")
    pts = viz.marks(frames["cam_head"], "scene", on_table=True)       # numbered points -> {k: world xyz}

    ov = viz.Overlay("cam_head", frame=frames["cam_head"], robot="arm_pair")
    g = ov.ghost("left", target=pose7, grip=0.8)                      # translucent cyan; RED where behind depth
    ov.show("grasp-2d")

    v = viz.View3D(center=pose7, center_frame="left", frames=frames, robot="arm_pair")
    g3 = v.ghost("left", target=pose7, grip=0.8)                      # multi-camera occlusion + between-jaws stats
    v.show("grasp-3d")                                                # default 2x2: jaws, along, top, iso
"""
from __future__ import annotations

from copy import copy
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np

from . import geometry as geo
from . import rgbd as rgbd_mod
from .client import CAMERAS
from ._arm_visual import (JAW_DEPTH as JAW_DEPTH, _between, _between_stats, _in_frame as _in_frame,
                          _mat34_to_np, _posed_arm, _state_arms, _visual_model_for, _wrist_cams_mesh)

COLORS = {"red": (235, 50, 60), "green": (60, 210, 90), "blue": (60, 130, 255), "yellow": (255, 215, 40),
          "cyan": (40, 225, 235), "magenta": (235, 70, 225), "orange": (255, 150, 30), "white": (255, 255, 255),
          "black": (0, 0, 0)}
BEHIND = COLORS["red"]
BETWEEN = (255, 40, 200)          # points between the jaws: hot pink
SELF_MARGIN = 0.006               # wrist camera self-surface exclusion radius (m)
SELF_MARGIN_FIXED = 0.012         # fixed camera self-surface exclusion radius (m)
BACKGROUND = (34, 36, 42)
GRIPPER_VIEWS = ("jaws", "along", "approach")
WORLD_VIEWS = ("top", "front", "back", "left", "right", "iso", "iso-right")
_WORLD_AZ_EL = {"front": (0, 0), "back": (180, 0), "left": (90, 0), "right": (-90, 0),
                "iso": (45, 35.26), "iso-right": (-45, 35.26)}
FOV_DEG = 24.0


def _self_margin(camera) -> float:
    return SELF_MARGIN if "wrist" in str(camera) else SELF_MARGIN_FIXED


def _cv2():
    import cv2
    return cv2


def _color(c, default="yellow"):
    c = default if c is None else c
    if isinstance(c, str):
        if c not in COLORS:
            raise ValueError(f"unknown colour {c!r}; names: {', '.join(COLORS)}, or an (r, g, b) tuple")
        return COLORS[c]
    return tuple(int(x) for x in c[:3])


def _text(img, s, org, color=(255, 255, 255), scale=None):
    """Text with dark outline, readable on any background.  The outline is the thickness-1 text shifted by 1 px in 8
    directions: OpenCV 5's font engine widens thicker text, so a thick outline drifts off the glyphs along the line."""
    cv2 = _cv2()
    scale = scale or max(0.4, img.shape[1] / 1300)
    x, y = int(org[0]), int(org[1])
    for dx, dy in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)):
        cv2.putText(img, s, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, _color(color), 1, cv2.LINE_AA)


def _text_width(s, scale) -> int:
    return _cv2().getTextSize(s, _cv2().FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]


def _wrap(s, width, scale) -> list[str]:
    out = []
    for part in s.split(" | "):
        line = ""
        for word in part.split(" "):
            cand = f"{line} {word}" if line else word
            if line and _text_width(cand, scale) > width:
                out.append(line)
                line = "  " + word
            else:
                line = cand
        out.append(line)
    return out


# ------------------------------------------------------------------------------------------------ show / grid / encode
def views_dir() -> Path:
    """Output directory for ``viz.show``: ``$COHERE_VIEWS_DIR``, else ``tools/.scratch/views`` (sandbox-writable), else ``.views``."""
    env = os.environ.get("COHERE_VIEWS_DIR")
    if env:
        d = Path(env)
    elif (Path.cwd() / "tools").is_dir():
        d = Path.cwd() / "tools" / ".scratch" / "views"
    else:
        d = Path.cwd() / ".views"
    d.mkdir(parents=True, exist_ok=True)
    return d


def as_rgb(img) -> np.ndarray:
    """Any image as H x W x 3 uint8 RGB (bool/grey -> grey, float depth/score -> turbo colormap with 0/NaN black)."""
    cv2 = _cv2()
    if isinstance(img, Overlay):
        return img.render()
    if isinstance(img, View3D):
        return img.render()
    a = np.asarray(img)
    if a.ndim == 3 and a.shape[2] >= 3:
        if a.dtype != np.uint8:
            a = np.clip(a * (255 if a.max() <= 1.0 else 1), 0, 255)
        return np.ascontiguousarray(a[..., :3], np.uint8)
    if a.ndim != 2:
        raise ValueError(f"not an image: shape {a.shape}")
    if a.dtype == bool:
        g = a.astype(np.uint8) * 255
    elif a.dtype == np.uint8:
        g = a
    else:
        f = a.astype(np.float64)
        ok = np.isfinite(f) & (f > 0)
        if not ok.any():
            return np.zeros(a.shape + (3,), np.uint8)
        lo, hi = np.percentile(f[ok], [1, 99])
        g = np.clip((f - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(cv2.applyColorMap(g, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        out[~ok] = 0
        return out
    return np.repeat(g[..., None], 3, axis=2)


def encode_jpeg(img, quality: int = 88) -> bytes:
    """RGB ndarray (or Overlay / View3D) -> JPEG bytes."""
    cv2 = _cv2()
    bgr = cv2.cvtColor(as_rgb(img), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def _safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(name)).strip("-.")[:60]
    return s or "view"


def show(name: str, img, note: str | None = None, quiet: bool = False) -> str:
    """Replace the named PNG preview and return its path."""
    cv2 = _cv2()
    rgb = as_rgb(img)
    name = _safe_name(name)
    d = views_dir()
    path = d / f"{name}.png"
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    with NamedTemporaryFile(dir=d, suffix=".png", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        if not cv2.imwrite(str(tmp), bgr):
            raise OSError("Could not encode PNG preview")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    if not quiet:
        print(f"[view] {name}: {path}" + (f" ({note})" if note else ""), flush=True)
    return str(path)


def grid(images, labels=None, cols: int = 2, width: int = 960) -> np.ndarray:
    """Tile images into one RGB image ``width`` pixels wide with corner labels."""
    cv2 = _cv2()
    ims = [as_rgb(i) for i in images]
    if not ims:
        raise ValueError("grid: no images")
    cols = max(1, min(cols, len(ims)))
    rows = -(-len(ims) // cols)
    cw = width // cols
    h0, w0 = ims[0].shape[:2]
    ch = int(round(cw * h0 / w0))
    out = np.zeros((rows * ch, cols * cw, 3), np.uint8)
    for i, im in enumerate(ims):
        h, w = im.shape[:2]
        k = min(cw / w, ch / h)
        small = cv2.resize(im, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
        y, x = (i // cols) * ch, (i % cols) * cw
        out[y:y + small.shape[0], x:x + small.shape[1]] = small
        if labels is not None and i < len(labels) and labels[i]:
            _text(out, str(labels[i]), (x + 6, y + max(18, small.shape[0] - 8)), (255, 255, 255), 0.5)
    return out


def show_cameras(name: str = "cameras", robot: str | None = None, frames=None, names=None,
                 width: int = 960, note: str | None = None, quiet: bool = False, session=None) -> str:
    """All cameras (or ``names``) tiled into one labelled grid image."""
    if frames is None:
        frames = rgbd_mod.grab(robot, names, depth=False, session=session)
    order = [n for n in (names or CAMERAS) if n in frames]
    order += [n for n in frames if n not in order and (names is None or n in names)]
    img = grid([frames[n].rgb for n in order], labels=order, cols=2 if len(order) > 1 else 1, width=width)
    return show(name, img, note=note, quiet=quiet)


# ------------------------------------------------------------------------------------------------ table_box / inside / marks
def table_box(robot: str | None = None, geometry: geo.RobotGeometry | None = None) -> tuple:
    """Volume over the table ``((x0, x1), (y0, y1), (z0, z1))`` in world metres."""
    if geometry is not None:
        return geometry.table_box()
    if robot:
        return geo.for_robot(robot).table_box()
    raise ValueError("A robot or workspace geometry is required")


def inside(frame: rgbd_mod.Frame, box) -> np.ndarray:
    """H x W bool: pixels whose depth puts them inside world ``box`` ``((x0, x1), (y0, y1), (z0, z1))``."""
    if frame.depth is None or frame.K is None or frame.T is None:
        raise ValueError("inside()/on_table need the frame's depth, intrinsics K, and known pose T")
    cv2 = _cv2()
    z = np.asarray(frame.depth, dtype=np.float64)
    H, W = z.shape
    ok = np.isfinite(z) & (z > 0.02) & (z < 5.0)
    K, T = np.asarray(frame.K, dtype=np.float64), np.asarray(frame.T, dtype=np.float64)
    v, u = np.mgrid[0:H, 0:W]
    xn, yn = rgbd_mod.unproject_pixels(u, v, K, getattr(frame, "dist", None))
    x, y = xn * z, yn * z
    P = [T[i, 0] * x + T[i, 1] * y + T[i, 2] * z + T[i, 3] for i in range(3)]
    keep = ok.copy()
    for c, (a, b) in zip(P, box):
        keep &= (c >= a) & (c <= b)
    closed = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool)
    return keep | (closed & ~ok)


def marks_with_image(frame: rgbd_mod.Frame, mask=None, step: int = 40, extra=None, max_marks: int = 60,
                     on_table: bool = False, within=None, output_frame: str = "world",
                     geometry: geo.RobotGeometry | None = None) -> tuple[dict, np.ndarray, list]:
    """Compute Set-of-Marks numbered 3D points and draw them on ``frame.rgb``.

    Returns ``(pts {k: xyz_ndarray}, annotated_rgb, meta_list [{"id", "uv", "xyz"}])``.  ``uv`` and ``extra`` are
    full-image pixels: on a cropped frame (``frame.roi``) the crop offset is added to ``uv`` and taken off ``extra``,
    so a ``uv`` can go straight to ``pixel_xyz`` / measure_3d of the uncropped image.
    """
    cv2 = _cv2()
    if frame.depth is None or frame.K is None or frame.T is None:
        raise ValueError("marks() requires depth, intrinsics K, and known camera pose T"
                         + (f" ({frame.pose_error})" if frame.pose_error else ""))
    if geometry is not None and geometry is not frame.geometry:
        frame = copy(frame)
        frame.geometry = geometry
    H, W = frame.depth.shape
    cand = []
    n_corners = 0
    m = None if mask is None else np.asarray(mask, dtype=bool)
    if on_table or within is not None:
        box = within if within is not None else table_box(geometry=frame.geometry)
        keep = inside(frame, box)
        m = keep if m is None else (m & keep)
    if m is not None:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cs:
            c = max(cs, key=cv2.contourArea)
            poly = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True).reshape(-1, 2)
            cand += [(int(u), int(v)) for u, v in poly]
            n_corners = len(poly)
    for v in range(step // 2, H, step):
        for u in range(step // 2, W, step):
            if m is None or m[v, u]:
                cand.append((u, v))
    du, dv = (frame.roi[0], frame.roi[1]) if frame.roi else (0, 0)
    cand += [(int(round(u)) - du, int(round(v)) - dv) for u, v in (extra or [])]
    corners, rest = [], []
    for i, (u, v) in enumerate(cand):
        if not (0 <= u < W and 0 <= v < H):
            continue
        p = frame.pixel_xyz(u, v, frame=output_frame, mask=m if i < len(cand) - len(extra or ()) else None)
        if p is not None:
            (corners if i < n_corners else rest).append((u, v, p))
    room = max(0, max_marks - len(corners))
    if len(rest) > room:
        idx = np.linspace(0, len(rest) - 1, room).round().astype(int) if room else []
        rest = [rest[i] for i in sorted(set(idx))]
    kept = corners + rest
    img = as_rgb(frame.rgb).copy()
    scale = max(0.35, W / 1800)
    pts, details = {}, []
    for k, (u, v, p) in enumerate(kept, 1):
        pts[k] = p
        details.append({"id": k, "uv": [int(u) + du, int(v) + dv], "xyz": [round(float(x), 4) for x in p]})
        cv2.circle(img, (u, v), 4, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, (u, v), 3, COLORS["yellow"], -1, cv2.LINE_AA)
        _text(img, str(k), (u + 5, v - 4), COLORS["yellow"], scale)
    return pts, img, details


def marks(frame: rgbd_mod.Frame, name: str | None = None, mask=None, step: int = 40, extra=None,
          max_marks: int = 60, quiet: bool = False, on_table: bool = False, within=None,
          picture: bool = True, output_frame: str = "world",
          geometry: geo.RobotGeometry | None = None) -> dict[int, np.ndarray]:
    """Numbered 3D marks on a camera frame (aligned with fast-RUA's ``viz.marks``).

    Returns ``{number: xyz (3,)}`` in ``output_frame`` (``"world"``, ``"left"``, or ``"right"``).
    With ``name``, prints ``[marks NAME] 1:(x,y,z) 2:...`` and saves ``views/NAME.png`` unless ``picture=False``.
    """
    pts, img, _ = marks_with_image(frame, mask=mask, step=step, extra=extra, max_marks=max_marks,
                                   on_table=on_table, within=within, output_frame=output_frame,
                                   geometry=geometry)
    if name is not None:
        if picture:
            show(name, img, quiet=quiet)
        if not quiet:
            print(f"[marks {_safe_name(name)}] " + " ".join(
                f"{k}:({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})" for k, p in pts.items()), flush=True)
    return pts


def _between_line(st) -> str:
    if st is None:
        return ""
    if st["gap_mm"] <= 0:
        return " | jaws closed: no gap"
    if not st["count"]:
        return f" | between the jaws: nothing seen (gap {st['gap_mm']:.0f} mm)"
    lo, hi = st["above_tips_mm"]
    return (f" | between the jaws: {st['count']} {st['unit']} across {st['span_fraction']:.0%} of the "
            f"{st['gap_mm']:.0f} mm gap, {lo:.0f}-{hi:.0f} mm above the tips")


def _tol(z):
    """Depth tolerance for behind-surface check (noise grows with distance)."""
    return np.maximum(0.006, 0.01 * z)


def _raster(V, F, color, K, T_cam, H, W, shade=True, near=0.03, dist=None):
    """Software triangle rasterizer -> (rgb float32 H x W x 3, depth Z float32 H x W with inf where empty)."""
    cv2 = _cv2()
    out = np.zeros((H, W, 3), np.float32)
    Z = np.full((H, W), np.inf, np.float32)
    if len(F) == 0 or T_cam is None or K is None:
        return out, Z
    cols = np.asarray(color, np.float32)
    cols = np.broadcast_to(cols, (len(F), 3)) if cols.ndim == 1 else cols
    C = V @ T_cam[:3, :3].T + T_cam[:3, 3]
    tri = C[F]
    keep = tri[:, :, 2].min(axis=1) > near
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    cen = tri.mean(axis=1)
    keep &= (n * cen).sum(axis=1) < 0
    tri, n, cen, cols = tri[keep], n[keep], cen[keep], cols[keep]
    if not len(tri):
        return out, Z
    uv_flat, _ = rgbd_mod.project_camera(tri.reshape(-1, 3), K, dist)
    uv = uv_flat.reshape(-1, 3, 2)
    finite = np.isfinite(uv).all(axis=(1, 2))
    uv, n, cen, cols = uv[finite], n[finite], cen[finite], cols[finite]
    if not len(uv):
        return out, Z
    lo, hi = uv.min(axis=1), uv.max(axis=1)
    keep = (hi[:, 0] >= 0) & (lo[:, 0] < W) & (hi[:, 1] >= 0) & (lo[:, 1] < H) & (np.abs(uv) < 1e5).all(axis=(1, 2))
    uv, n, cen, cols = uv[keep], n[keep], cen[keep], cols[keep]
    if not len(uv):
        return out, Z
    cos = np.abs((n * cen).sum(axis=1)) / (np.linalg.norm(n, axis=1) * np.linalg.norm(cen, axis=1) + 1e-12)
    level = 0.35 + 0.65 * cos if shade else np.ones(len(cos))
    zmean = cen[:, 2]
    pts = np.round(uv * 16).astype(np.int32)
    for i in np.argsort(-zmean):
        cv2.fillConvexPoly(out, pts[i], tuple(float(x) for x in cols[i] * level[i]), cv2.LINE_8, 4)
        cv2.fillConvexPoly(Z, pts[i], float(zmean[i]), cv2.LINE_8, 4)
    return out, Z


def _arms_now_mask(robot: str, layout: geo.RobotGeometry, state, K, T_cam, H, W, dist=None) -> np.ndarray:
    """Pixel mask of both arms (with their wrist cameras) where they currently sit (slightly dilated) so they aren't
    counted as obstacles."""
    cv2 = _cv2()
    mask = np.zeros((H, W), dtype=bool)
    arms = _state_arms(state)
    if not arms or T_cam is None or K is None:
        return mask
    vm = _visual_model_for(robot, layout.arm_model)
    if vm is None:
        return mask
    for side in ("left", "right"):
        if side not in arms or (arms[side].get("joints") is None and arms[side].get("pose") is None):
            continue
        try:
            g = _posed_arm(robot, layout, state, side, parts="arm")
        except ValueError:
            continue
        _, Z = _raster(g["V"], g["F"], (255, 255, 255), K, T_cam, H, W, shade=False, dist=dist)
        mask |= np.isfinite(Z)
    V, F = _wrist_cams_mesh(layout, state)
    _, Z = _raster(V, F, (255, 255, 255), K, T_cam, H, W, shade=False, dist=dist)
    mask |= np.isfinite(Z)
    return cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)


def _self_surface(robot: str, layout: geo.RobotGeometry, state, lo, hi, spacing: float = 0.003) -> np.ndarray:
    """Sample points on both arms' (and their wrist cameras') current surfaces inside box ``lo..hi`` for 3D
    self-filtering."""
    arms = _state_arms(state)
    vm = _visual_model_for(robot, layout.arm_model) if arms else None
    if vm is None:
        return np.zeros((0, 3), dtype=np.float64)
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    out, meshes = [], []
    rng = np.random.default_rng(0)
    for side in ("left", "right"):
        if side not in arms or (arms[side].get("joints") is None and arms[side].get("pose") is None):
            continue
        try:
            g = _posed_arm(robot, layout, state, side, parts="arm")
        except ValueError:
            continue
        meshes.append((g["V"], g["F"]))
    for V, F in (*meshes, _wrist_cams_mesh(layout, state)):
        if not len(F):
            continue
        tri = V[F]
        near = np.any(np.all((tri >= lo) & (tri <= hi), axis=2), axis=1)
        tri = tri[near]
        if not len(tri):
            continue
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        n = np.clip(np.ceil(2.0 * area / spacing ** 2).astype(int), 1, 200)
        idx = np.repeat(np.arange(len(tri)), n)
        a, b = rng.random(len(idx)), rng.random(len(idx))
        flip = a + b > 1
        a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
        t = tri[idx]
        out.append(t[:, 0] + a[:, None] * (t[:, 1] - t[:, 0]) + b[:, None] * (t[:, 2] - t[:, 0]))
    return np.concatenate(out) if out else np.zeros((0, 3), dtype=np.float64)


def _not_self(P: np.ndarray, S: np.ndarray, margin: float | None = None) -> np.ndarray:
    margin = SELF_MARGIN if margin is None else margin
    if margin <= 0 or not len(S) or not len(P):
        return np.ones(len(P), dtype=bool)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(S).query(P, distance_upper_bound=margin)
    return ~np.isfinite(d)


def _box_edges(o: "Overlay", box: dict, col):
    cv2 = _cv2()
    G = box["T"]
    corners = np.array([[s, n, a] for s in box["s"] for n in box["n"] for a in box["a"]], dtype=np.float64)
    Wc = corners @ G[:3, :3].T + G[:3, 3]
    uv, z = o.uv(Wc)
    if (z <= 0).any() or not np.isfinite(uv).all():
        return
    for i in range(8):
        for k in (1, 2, 4):
            if i & k == 0:
                cv2.line(o.img, o._px(uv[i]), o._px(uv[i | k]), col, 1, cv2.LINE_AA)


def _outline_and_mark(o: "Overlay", cover: np.ndarray, T_tcp: np.ndarray, col, label: str, cross: bool = True):
    cv2 = _cv2()
    cs, _ = cv2.findContours(cover.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o.img, cs, -1, col, 1, cv2.LINE_AA)
    if not cross and not label:
        return
    uv, z = o.uv(T_tcp[:3, 3])
    if o._inside(uv[0], z[0]):
        c = o._px(uv[0])
        if cross:
            cv2.drawMarker(o.img, c, (0, 0, 0), cv2.MARKER_CROSS, 16, 4, cv2.LINE_AA)
            cv2.drawMarker(o.img, c, col, cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
        if label:
            _text(o.img, label, (c[0] + 9, c[1] - 9), col)


def _ghost_line(arm, label, target, q, grip, info, any_behind, any_shown) -> str:
    where = "where it is now" if target is None and q is None else "at the target" if target is not None else "at q"
    line = f"{label or arm + ' ghost'} ({where}"
    if grip is not None:
        line += f", grip {grip:.2f}"
    if target is not None:
        line += ", IK ok" if info["ik_ok"] else f", IK MISSES by {1000 * info['error_m']:.0f} mm"
    line += ")" + (f": {info['behind_fraction']:.0%} behind surface (red)" if any_behind else "")
    if not any_shown:
        line += ": out of view"
    return line


# ------------------------------------------------------------------------------------------------ Overlay
class Overlay:
    """A camera frame to draw world/arm geometry and ghost grippers onto (aligned with fast-RUA's ``viz.Overlay``)."""

    def __init__(self, camera: str = "cam_head", frame: rgbd_mod.Frame | None = None, *,
                 robot: str | None = None, state=None, session=None,
                 geometry: geo.RobotGeometry | None = None):
        cv2 = _cv2()
        self.camera = camera
        self.session = session
        self.robot = robot or (session.robot if session is not None else "default")
        self.geometry = geometry if geometry is not None else (
            frame.geometry if (frame is not None and frame.geometry is not None)
            else geo.for_robot(self.robot))
        self._state = state
        if frame is None:
            if session is not None or robot is not None:
                obs = session.observe(wait=5.0, cameras=(camera,), depth=True) if session is not None else None
                if obs is not None and self._state is None:
                    self._state = obs
                frame = rgbd_mod.grab(self.robot, (camera,), depth=True, session=session, obs=obs,
                                      geometry=self.geometry)[camera]
            else:
                raise ValueError("give frame= or robot=/session=")
        self.frame = frame
        self.img = np.ascontiguousarray(as_rgb(frame.rgb)).copy()
        H, W = self.img.shape[:2]
        K = None if frame.K is None else np.asarray(frame.K, dtype=np.float64)
        depth = getattr(frame, "depth", None)
        if depth is not None and depth.shape[:2] != (H, W):
            if K is not None:
                sx, sy = W / depth.shape[1], H / depth.shape[0]
                K = np.diag([sx, sy, 1.0]) @ K
            depth = cv2.resize(np.asarray(depth, np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
        self.K = K
        self.dist = getattr(frame, "dist", None)
        self.depth = None if depth is None else np.asarray(depth, dtype=np.float32)
        self.T = None if frame.T is None else np.asarray(frame.T, dtype=np.float64)
        self.T_cam = None if self.T is None else np.linalg.inv(self.T)
        self.legend: list[tuple[str, tuple[int, int, int]]] = []
        self.ghosts: list[dict] = []
        self._rings: list[tuple[int, int, int]] = []          # point rings (u, v, radius): labels keep clear of them
        self._labels: list[tuple] = []                        # (text, anchor, gap, colour) of points and boxes: placed
                                                              # last, when rendered (_labelled), so nothing crosses them

    def state(self):
        if self._state is None and self.session is not None:
            self._state = self.session.observe(wait=2.0, cameras=())
        return self._state

    def uv(self, points, frame: str = "world"):
        """Project 3D points (3, N x 3, or 4x4 poses) in ``frame`` -> ``(pixels N x 2, optical z N)``."""
        if self.T_cam is None or self.K is None:
            raise ValueError(f"camera {self.camera} has no known pose/intrinsics")
        P = np.asarray(points, dtype=np.float64)
        if P.ndim == 2 and P.shape == (4, 4):
            P = P[None]
        if P.ndim == 3:
            P = P[:, :3, 3]
        P = np.atleast_2d(P)[:, :3]
        if frame in ("left", "right"):
            T_wb = _mat34_to_np(self.geometry.arm_base(frame))
            P = P @ T_wb[:3, :3].T + T_wb[:3, 3]
        C = P @ self.T_cam[:3, :3].T + self.T_cam[:3, 3]
        return rgbd_mod.project_camera(C, self.K, self.dist)

    def _px(self, uv):
        return int(round(float(uv[0]))), int(round(float(uv[1])))

    def _inside(self, uv, z):
        H, W = self.img.shape[:2]
        return (z > 0 and math.isfinite(float(uv[0])) and math.isfinite(float(uv[1]))
                and -W < uv[0] < 2 * W and -H < uv[1] < 2 * H)

    def text(self, line: str, color="white"):
        self.legend.append((str(line), _color(color, "white")))

    def point(self, xyz, label=None, color="yellow", radius=None, frame: str = "world"):
        """Hollow rings (the pixel under each stays visible); each label goes beside its ring when rendered
        (``_labelled``)."""
        cv2 = _cv2()
        col = _color(color)
        radius = radius or max(3, self.img.shape[1] // 160)
        uv, z = self.uv(xyz, frame=frame)
        labels = label if isinstance(label, (list, tuple)) else [label] * len(uv)
        for p, zz, lab in zip(uv, z, labels):
            if not self._inside(p, zz):
                continue
            c = self._px(p)
            cv2.circle(self.img, c, radius + 1, (0, 0, 0), 1, cv2.LINE_AA)    # a dark edge: shows on a white table
            cv2.circle(self.img, c, radius, col, 1, cv2.LINE_AA)
            self._rings.append((*c, radius))
            if lab:
                self._labels.append((str(lab), c, radius + 3, col))

    def _labelled(self):
        """-> (a copy of the image with the labels of points and boxes, the rectangles they took, the labels left off
        as "text at (u, v)").  Each label goes to the first of 8 spots around its anchor (up-right first; its ``gap``
        px off, then twice that) inside the image, clear of every ring and earlier label, with its centre nearer its
        anchor than any other ring (so it reads as that ring's)."""
        img, left = self.img.copy(), []
        taken = [(u - r - 2, v - r - 2, u + r + 3, v + r + 3) for u, v, r in self._rings]
        H, W = img.shape[:2]
        scale = max(0.4, W / 1300)
        spots = ((1, -1), (1, 0), (1, 1), (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1))
        for s, c, gap, col in self._labels:
            (w, h), base = _cv2().getTextSize(s, _cv2().FONT_HERSHEY_SIMPLEX, scale, 1)
            tw, th = w + 2, h + base + 2                       # with the 1 px outline
            for d, (ax, ay) in ((d, a) for d in (gap, 2 * gap) for a in spots):
                x = c[0] + (d if ax > 0 else -d - tw if ax < 0 else -tw // 2)
                y = c[1] + (d if ay > 0 else -d - th if ay < 0 else -th // 2)
                r = (x, y, x + tw, y + th)
                center = (x + tw / 2, y + th / 2)
                distance = math.dist(center, c)
                if (x >= 0 and y >= 0 and x + tw < W and y + th < H
                        and not any(r[0] < t[2] and t[0] < r[2] and r[1] < t[3] and t[1] < r[3] for t in taken)
                        and all(math.dist(center, ring[:2]) > distance for ring in self._rings if ring[:2] != c)):
                    _text(img, s, (x + 1, y + 1 + h), col, scale)
                    taken.append(r)
                    break
            else:
                left.append(f"{s} at ({c[0]}, {c[1]})")
        return img, taken, left

    def points(self, P, color="yellow", size: int = 2, frame: str = "world"):
        uv, z = self.uv(P, frame=frame)
        H, W = self.img.shape[:2]
        ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        u, v = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
        col = np.array(_color(color), np.uint8)
        for du in range(-(size // 2), size - size // 2):
            for dv in range(-(size // 2), size - size // 2):
                self.img[np.clip(v + dv, 0, H - 1), np.clip(u + du, 0, W - 1)] = col

    def pose(self, T, label=None, size: float = 0.05, frame: str = "world"):
        cv2 = _cv2()
        T = np.asarray(T, dtype=np.float64)
        ends = [T[:3, 3]] + [T[:3, 3] + size * T[:3, i] for i in range(3)]
        uv, z = self.uv(np.array(ends), frame=frame)
        if not self._inside(uv[0], z[0]):
            return
        o = self._px(uv[0])
        for i, col in enumerate(("red", "green", "blue")):
            if z[i + 1] > 0 and np.isfinite(uv[i + 1]).all():
                cv2.arrowedLine(self.img, o, self._px(uv[i + 1]), (0, 0, 0), 4, cv2.LINE_AA, tipLength=0.2)
                cv2.arrowedLine(self.img, o, self._px(uv[i + 1]), COLORS[col], 2, cv2.LINE_AA, tipLength=0.2)
        if label:
            _text(self.img, str(label), (o[0] + 6, o[1] + 16))

    def path(self, points, label=None, color="cyan", frame: str = "world"):
        cv2 = _cv2()
        col = _color(color)
        uv, z = self.uv(points, frame=frame)
        pts = [self._px(p) for p, zz in zip(uv, z) if self._inside(p, zz)]
        if len(pts) >= 2:
            arr = np.array(pts, np.int32)
            cv2.polylines(self.img, [arr], False, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.polylines(self.img, [arr], False, col, 2, cv2.LINE_AA)
            cv2.arrowedLine(self.img, pts[-2], pts[-1], col, 2, cv2.LINE_AA, tipLength=min(
                0.5, 12 / max(1, math.hypot(pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]))))
        for p in pts:
            cv2.circle(self.img, p, 3, col, -1, cv2.LINE_AA)
        if label and pts:
            _text(self.img, str(label), (pts[-1][0] + 6, pts[-1][1] + 14), col)

    def mask(self, m, color="orange", label=None, alpha: float = 0.35):
        cv2 = _cv2()
        m = np.asarray(m, dtype=bool)
        H, W = self.img.shape[:2]
        if m.shape != (H, W):
            m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        col = np.array(_color(color), dtype=float)
        self.img[m] = (self.img[m] * (1 - alpha) + col * alpha).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(self.img, cs, -1, tuple(int(c) for c in col), 1, cv2.LINE_AA)
        if label and cs:
            x, y, _, _ = cv2.boundingRect(max(cs, key=cv2.contourArea))
            _text(self.img, str(label), (x, max(12, y - 4)), tuple(int(c) for c in col))

    def box(self, u0, v0, u1, v1, label=None, color="yellow"):
        """A rectangle; its label at its top-left corner where free (placed with point's labels: ``_labelled``)."""
        cv2 = _cv2()
        col = _color(color)
        corner = (int(u0), int(v0))
        cv2.rectangle(self.img, corner, (int(u1), int(v1)), col, 2, cv2.LINE_AA)
        if label:
            self._labels.append((str(label), corner, 2, col))

    def _arms_now(self) -> np.ndarray:
        if getattr(self, "_arms_mask", None) is None:
            self._arms_mask = _arms_now_mask(self.robot, self.geometry, self.state(),
                                             self.K, self.T_cam, *self.img.shape[:2], dist=self.dist)
        return self._arms_mask

    def ghost(self, arm: str, target=None, q=None, grip=None, width=None, color="cyan", label=None,
              alpha: float = 0.45, parts: str | None = None, target_frame: str | None = None, seed=None,
              cross: bool = True, legend: bool = True) -> dict:
        """Render ``arm`` where ``target`` (arm-base 7-pose or world 4x4) or ``q`` puts it (or current pose).

        Translucent ``color`` where visible, RED where behind a seen depth surface, hot pink for points between jaws.
        ``seed``: arm state (obs / arms dict) the ghost is placed from -- IK seed, pose and gripper when not given --
        instead of this view's state (which still masks the arms seen in the image).
        """
        parts = parts or ("fingers" if "wrist" in str(self.camera) else "gripper")
        g = _posed_arm(self.robot, self.geometry, self.state() if seed is None else seed, arm, target=target, q=q,
                       grip=grip, width=width, parts=parts, target_frame=target_frame)
        info = g["info"]
        rgb, Z = _raster(g["V"], g["F"], _color(color, "cyan"), self.K, self.T_cam, *self.img.shape[:2],
                         near=0.05, dist=self.dist)
        cover = np.isfinite(Z)
        behind = np.zeros_like(cover)
        if self.depth is not None:
            real = self.depth
            seen = np.isfinite(real) & (real > 0.02) & ~self._arms_now()
            behind = cover & seen & (real < Z - _tol(np.where(cover, Z, 0)))
        front = cover & ~behind
        img = self.img.astype(np.float32)
        img[front] = img[front] * (1 - alpha) + rgb[front] * alpha
        img[behind] = img[behind] * (1 - alpha) + np.array(BEHIND, np.float32) * alpha
        self.img = img.astype(np.uint8)
        mark_label = f"{arm} ghost" if label is None else str(label)
        _outline_and_mark(self, cover, info["T"], _color(color, "cyan"), mark_label, cross=cross)
        n, nb = int(cover.sum()), int(behind.sum())
        if self.depth is None:                        # nothing to check against: unknown, not "nothing behind"
            info.update(pixels=n, behind_pixels=None, behind_fraction=None, between=None)
        else:
            info.update(pixels=n, behind_pixels=nb, behind_fraction=round(nb / n, 3) if n else 0.0, between=None)
        box = info.get("jaw_box")
        if box is not None and self.depth is not None and self.T is not None and self.K is not None:
            H, W = self.depth.shape
            v, u = np.mgrid[0:H, 0:W].reshape(2, -1)
            z = self.depth.reshape(-1).astype(np.float64)
            ok = np.isfinite(z) & (z > 0.02) & ~self._arms_now().reshape(-1)
            u, v, z = u[ok], v[ok], z[ok]
            xn, yn = rgbd_mod.unproject_pixels(u, v, self.K, self.dist)
            Pc = np.stack([xn * z, yn * z, z], axis=1)
            Pw = Pc @ self.T[:3, :3].T + self.T[:3, 3]
            c = info["T"][:3, 3]
            S = _self_surface(self.robot, self.geometry, self.state(), c - 0.15, c + 0.15)
            mine = _not_self(Pw, S, _self_margin(self.camera)) if len(S) else np.ones(len(Pw), bool)
            u, v, Pw = u[mine], v[mine], Pw[mine]
            in_box, L = _between(Pw, box)
            if in_box.any():
                img = self.img.astype(np.float32)
                img[v[in_box], u[in_box]] = img[v[in_box], u[in_box]] * 0.3 + np.array(BETWEEN, np.float32) * 0.7
                self.img = img.astype(np.uint8)
            _box_edges(self, box, BETWEEN)
            info["between"] = _between_stats(L[in_box], box, "pixels")
        if legend:
            self.text(_ghost_line(arm, label, target, q, info["gripper"], info, bool(nb), bool(n))
                      + (" | no depth: occlusion not checked" if self.depth is None else _between_line(info["between"])),
                      "white" if info["ik_ok"] else "red")
        self.ghosts.append(info)
        return info

    def render(self) -> np.ndarray:
        img, _, left = self._labelled()
        legend = self.legend + ([("too dense to label: " + ", ".join(left), _color("white"))] if left else [])
        if legend:
            scale = max(0.4, img.shape[1] / 1300)
            lines = [(part, col) for s, col in legend for part in _wrap(s, img.shape[1] - 12, scale)]
            lh = int(22 * scale / 0.5)
            wmax = max(_text_width(s, scale) for s, _ in lines) + 12
            h = lh * len(lines) + 8
            band = img[:h, :min(wmax, img.shape[1])]
            band[:] = (band * 0.35).astype(np.uint8)
            for i, (s, col) in enumerate(lines):
                _text(img, s, (6, lh * (i + 1)), col, scale)
        return img

    def show(self, name: str, note: str | None = None, quiet: bool = False) -> str:
        return show(name, self.render(), note=note, quiet=quiet)


# ------------------------------------------------------------------------------------------------ View3D
def look(eye, at, up=(0, 0, 1)) -> np.ndarray:
    """Virtual camera pose ``world <- optical`` (+z forward, +y down) at ``eye`` looking at ``at``."""
    eye, at, up = (np.asarray(x, dtype=np.float64)[:3] for x in (eye, at, up))
    z = at - eye
    z /= np.linalg.norm(z)
    y = -(up - (up @ z) * z)
    if np.linalg.norm(y) < 1e-6:
        alt = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        y = -(alt - (alt @ z) * z)
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = np.cross(y, z), y, z, eye
    return T


def _cloud(frame: rgbd_mod.Frame, box, drop=None):
    """World points + RGB + point spacing from one RGB-D frame, removing depth-jump flying pixels."""
    d = np.asarray(frame.depth, dtype=np.float32)
    H, W = d.shape
    dd = np.where(np.isfinite(d), d, 0.0)
    jump = np.zeros((H, W), dtype=np.float32)
    jump[:, 1:] = np.maximum(jump[:, 1:], np.abs(dd[:, 1:] - dd[:, :-1]))
    jump[:, :-1] = np.maximum(jump[:, :-1], np.abs(dd[:, 1:] - dd[:, :-1]))
    jump[1:] = np.maximum(jump[1:], np.abs(dd[1:] - dd[:-1]))
    jump[:-1] = np.maximum(jump[:-1], np.abs(dd[1:] - dd[:-1]))
    bad = jump > np.maximum(0.01, 0.02 * dd)
    if drop is not None and drop.shape == (H, W):
        bad |= drop
    v, u = np.mgrid[0:H, 0:W].reshape(2, -1)
    z = d.reshape(-1).astype(np.float64)
    ok = np.isfinite(z) & (z > 0.05) & (z < 3.0) & ~bad.reshape(-1)
    u, v, z = u[ok], v[ok], z[ok]
    if not len(u):
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8), np.zeros(0)
    K, T = np.asarray(frame.K, dtype=np.float64), np.asarray(frame.T, dtype=np.float64)
    xn, yn = rgbd_mod.unproject_pixels(u, v, K, getattr(frame, "dist", None))
    x, y = xn * z, yn * z
    P = np.stack([x, y, z], axis=1) @ T[:3, :3].T + T[:3, 3]
    keep = np.all((P >= box[0]) & (P <= box[1]), axis=1)
    rgb = as_rgb(frame.rgb)
    if rgb.shape[:2] != (H, W):
        rgb = _cv2().resize(rgb, (W, H), interpolation=_cv2().INTER_NEAREST)
    return P[keep], rgb[v[keep], u[keep]], z[keep] / K[0, 0]


def _splat(groups, K, T_cam, H, W):
    """Z-buffered square-splat renderer -> (RGB uint8 H x W x 3, Z float32 H x W)."""
    img = np.empty((H, W, 3), np.uint8)
    img[:] = BACKGROUND
    Z = np.full((H, W), np.inf, np.float32)
    us, vs, zs, cs = [], [], [], []
    for P, C, size in groups:
        if not len(P):
            continue
        Pc = P @ T_cam[:3, :3].T + T_cam[:3, 3]
        ok = Pc[:, 2] > 0.02
        Pc, C = Pc[ok], C[ok]
        if not len(Pc):
            continue
        u = np.round(K[0, 0] * Pc[:, 0] / Pc[:, 2] + K[0, 2]).astype(np.int64)
        v = np.round(K[1, 1] * Pc[:, 1] / Pc[:, 2] + K[1, 2]).astype(np.int64)
        for du in range(-(size // 2), size - size // 2):
            for dv in range(-(size // 2), size - size // 2):
                us.append(u + du)
                vs.append(v + dv)
                zs.append(Pc[:, 2])
                cs.append(C)
    if not us:
        return img, Z
    u, v, z, c = (np.concatenate(a) for a in (us, vs, zs, cs))
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    li, z, c = v[ok] * W + u[ok], z[ok], c[ok]
    if not len(li):
        return img, Z
    order = np.lexsort((z, li))
    li, z, c = li[order], z[order], c[order]
    first = np.r_[True, li[1:] != li[:-1]]
    img.reshape(-1, 3)[li[first]] = c[first]
    Z.reshape(-1)[li[first]] = z[first]
    return img, Z


class View3D:
    """Multi-camera fused 3D point cloud rendered from virtual gripper/world cameras (aligned with fast-RUA)."""

    def __init__(self, center=None, radius: float = 0.12, *, frames=None, robot: str | None = None,
                 state=None, session=None, geometry: geo.RobotGeometry | None = None,
                 cameras=None, size=(480, 360), section: float = 0.04, jaw_section: float = 0.02,
                 center_frame: str = "world"):
        self.session = session
        self.robot = robot or (session.robot if session is not None else "default")
        self._state = state
        if frames is None:
            if session is not None or robot is not None:
                obs = session.observe(wait=5.0, cameras=cameras or CAMERAS, depth=True) if session is not None else None
                if obs is not None and self._state is None:
                    self._state = obs
                frames = rgbd_mod.grab(self.robot, cameras, depth=True, session=session, obs=obs,
                                       geometry=geometry)
            else:
                raise ValueError("give frames= or robot=/session=")
        any_geometry = next((f.geometry for f in frames.values() if f.geometry is not None), None)
        self.geometry = geometry or any_geometry or geo.for_robot(self.robot)
        self.frames = {k: f for k, f in frames.items()
                       if f.T is not None and f.K is not None and getattr(f, "depth", None) is not None}
        self.center = None if center is None else self._point(center, center_frame)
        self.radius, self.size = float(radius), tuple(size)
        self.section, self.jaw_section = section, jaw_section
        self.legend: list[tuple[str, tuple[int, int, int]]] = []
        self.ghosts: list[dict] = []
        self._ghost_draw: list = []
        self._marks: list = []
        self._views2d: dict[str, Overlay] = {}
        self._cloud_groups = None

    def _point(self, p, frame: str = "world") -> np.ndarray:
        arr = np.asarray(p, dtype=np.float64)
        xyz = arr[:3, 3].copy() if arr.shape == (4, 4) else arr.reshape(-1)[:3].copy()
        if frame in ("left", "right"):
            return np.asarray(self.geometry.arm_to_world_point(frame, xyz), dtype=np.float64)
        return xyz

    def state(self):
        if self._state is None and self.session is not None:
            self._state = self.session.observe(wait=2.0, cameras=())
        return self._state

    def _camera(self, name: str) -> Overlay:
        if name not in self._views2d:
            self._views2d[name] = Overlay(name, frame=self.frames[name], robot=self.robot,
                                          state=self.state(), geometry=self.geometry)
        return self._views2d[name]

    def text(self, line: str, color="white"):
        self.legend.append((str(line), _color(color, "white")))

    def point(self, *a, **kw):
        self._marks.append(("point", a, kw))

    def points(self, *a, **kw):
        self._marks.append(("points", a, kw))

    def path(self, *a, **kw):
        self._marks.append(("path", a, kw))

    def pose(self, *a, **kw):
        self._marks.append(("pose", a, kw))

    def ghost(self, arm: str, target=None, q=None, grip=None, width=None, color="cyan", label=None,
              parts: str = "gripper", target_frame: str | None = None, seed=None,
              cross: bool = True, legend: bool = True) -> dict:
        """Render ghost gripper into 3D views with multi-camera occlusion voting and fused between-jaws stats
        (``seed`` as in ``Overlay.ghost``)."""
        g = _posed_arm(self.robot, self.geometry, self.state() if seed is None else seed, arm, target=target, q=q,
                       grip=grip, width=width, parts=parts, target_frame=target_frame)
        V, F, info = g["V"], g["F"], g["info"]
        tri = V[F]
        cen = tri.mean(axis=1)
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        seen_n = np.zeros(len(F), dtype=int)
        hid_n = np.zeros(len(F), dtype=int)
        for name in self.frames:
            o = self._camera(name)
            if o.depth is None or o.K is None or o.T_cam is None:
                continue
            uv, z = o.uv(cen)
            H, W = o.depth.shape
            u, v = np.round(uv[:, 0]), np.round(uv[:, 1])
            in_img = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            ui, vi = u[in_img].astype(int), v[in_img].astype(int)
            real = o.depth[vi, ui]
            seen = np.isfinite(real) & (real > 0.02) & ~o._arms_now()[vi, ui]
            hid = seen & (real < z[in_img] - _tol(z[in_img]))
            seen_n[in_img] += seen
            hid_n[in_img] += hid
        hidden = (2 * hid_n >= seen_n) & ((hid_n >= 2) | ((hid_n == 1) & (seen_n == 1)))
        col = np.array(_color(color, "cyan"), dtype=np.float32)
        colors = np.where(hidden[:, None], np.array(BEHIND, dtype=np.float32), col)
        frac = float(area[hidden].sum() / area.sum()) if area.sum() > 0 else 0.0
        info.update(behind_fraction=round(frac, 3))
        mark_label = f"{arm} ghost" if label is None else str(label)
        self._ghost_draw.append((V, F, colors, tuple(int(c) for c in col), mark_label,
                                 info["T"], g["is_finger"], bool(cross)))
        if self.center is None:
            self.center = info["T"][:3, 3].copy()
        info["between"] = None
        if info.get("jaw_box") is not None:
            parts = [_between(points, info["jaw_box"]) for points, _, _ in self._groups()]
            inside = np.concatenate([local[mask] for mask, local in parts]) if parts else np.zeros((0, 3))
            info["between"] = _between_stats(inside, info["jaw_box"])
        if legend:
            self.legend.append((_ghost_line(arm, label, target, q, info["gripper"], info, bool(hidden.any()), True)
                                + _between_line(info["between"]), (255, 255, 255) if info["ik_ok"] else _color("red")))
        self.ghosts.append(info)
        return info

    def _gripper_axes(self):
        g = next((g for g in self.ghosts if g.get("jaw_axis") is not None), None)
        if g is None:
            return None
        T = g["T"]
        app = T[:3, 2] / np.linalg.norm(T[:3, 2])
        jaw = g["jaw_axis"] - (g["jaw_axis"] @ app) * app
        jaw /= np.linalg.norm(jaw)
        nrm = np.cross(app, jaw)
        if nrm[0] > 0:
            nrm = -nrm
        if jaw[1] < 0:
            jaw = -jaw
        return T[:3, 3].copy(), app, jaw, nrm

    def _view(self, spec) -> dict:
        c, d = self.center, self.radius * 1.25 / np.tan(np.radians(FOV_DEG / 2))
        out = {"section": None, "about": c, "keep": None}
        level = self.section
        if isinstance(spec, str):
            if spec in GRIPPER_VIEWS:
                axes = self._gripper_axes()
                if axes is None:
                    raise ValueError(f"view {spec!r} needs a ghost first (or use {WORLD_VIEWS})")
                tcp, app, jaw, nrm = axes
                if spec == "jaws":
                    return dict(out, title="jaws: through gap, along normal", about=tcp,
                                T=look(tcp - d * nrm, tcp, up=-app), section=self.jaw_section)
                if spec == "along":
                    return dict(out, title="along jaws closing line", about=tcp,
                                T=look(tcp - d * jaw, tcp, up=-app), section=level)
                return dict(out, title="approach: down gripper axis", T=look(tcp - d * app, tcp, up=nrm),
                            keep=lambda P: ((P - tcp) * app).sum(axis=1) > -0.06)
            if spec == "top":
                return dict(out, title="top (far side up)", T=look(c + [0, 0, d], c, up=(1, 0, 0)))
            if spec not in WORLD_VIEWS:
                raise ValueError(f"unknown view {spec!r}; choose from {GRIPPER_VIEWS + WORLD_VIEWS}, (az, el), or 4x4")
            az, el = _WORLD_AZ_EL[spec]
            title = {"front": "front (from +x)", "back": "back (from -x)", "left": "left (from +y)",
                     "right": "right (from -y)", "iso": "iso (front-left)", "iso-right": "iso (front-right)"}[spec]
        else:
            arr = np.asarray(spec, dtype=np.float64)
            if arr.shape == (4, 4):
                return dict(out, title="custom camera", T=arr, section=level if abs(arr[2, 2]) < 0.35 else None)
            if arr.shape != (2,):
                raise ValueError(f"view must be preset name, (az, el), or 4x4 pose (got {spec!r})")
            az, el = float(arr[0]), float(arr[1])
            title = f"az {az:.0f} deg, el {el:.0f} deg"
        e = np.array([math.cos(math.radians(el)) * math.cos(math.radians(az)),
                      math.cos(math.radians(el)) * math.sin(math.radians(az)), math.sin(math.radians(el))])
        return dict(out, title=title, T=look(c + d * e, c, up=(1, 0, 0) if el > 80 else (0, 0, 1)),
                    section=level if abs(el) <= 20 else None)

    def _groups(self):
        if self._cloud_groups is None:
            r = self.radius
            box = np.array([self.center - [1.6 * r, 1.6 * r, 1.6 * r], self.center + [1.6 * r, 1.6 * r, 1.6 * r]])
            box[0, 2] = min(box[0, 2], self.geometry.table_z - 0.02)
            dist = r * 1.25 / math.tan(math.radians(FOV_DEG / 2))
            pixel_m = dist / ((self.size[0] / 2) / math.tan(math.radians(FOV_DEG / 2)))
            self._cloud_groups = []
            S = _self_surface(self.robot, self.geometry, self.state(),
                              box[0] - SELF_MARGIN_FIXED, box[1] + SELF_MARGIN_FIXED)
            for name, f in self.frames.items():
                drop = self._camera(name)._arms_now() if self.state() is not None else None
                P, C, spacing = _cloud(f, box, drop)
                if len(P) and len(S):
                    keep = _not_self(P, S, _self_margin(name))
                    P, C, spacing = P[keep], C[keep], spacing[keep]
                if len(P):
                    self._cloud_groups.append((P, C, int(np.clip(np.ceil(np.median(spacing) / pixel_m), 1, 4))))
        return self._cloud_groups

    def _render_one(self, spec, groups):
        cv2 = _cv2()
        W, H = self.size
        view = self._view(spec)
        title, T = view["title"], view["T"]
        side = abs(T[2, 2]) < 0.35
        f = (W / 2) / math.tan(math.radians(FOV_DEG / 2))
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
        T_cam = np.linalg.inv(T)
        if view["section"]:
            fwd, about, sec = T[:3, 2], view["about"], view["section"]
            groups = [(P[m], C[m], sz) for P, C, sz in groups
                      for m in [np.abs(((P - about) * fwd).sum(axis=1)) <= sec]]
            title += f", slice +-{100 * sec:.0f} cm"
        if view["keep"] is not None:
            groups = [(P[m], C[m], sz) for P, C, sz in groups for m in [view["keep"](P)]]
        img, Zp = _splat(groups, K, T_cam, H, W)
        o = Overlay(title, frame=SimpleNamespace(rgb=img, depth=None, K=K, T=T, geometry=self.geometry),
                    robot=self.robot, state=self.state(), geometry=self.geometry)
        c, r = self.center, self.radius
        dist = float(np.linalg.norm(T[:3, 3] - c))
        labels = []
        if side:
            right = T[:3, 0] * 2.5 * r
            guide = o.img.copy()
            for zc in range(int(math.floor((c[2] - 1.3 * r) * 100)), int(math.ceil((c[2] + 1.3 * r) * 100)) + 1):
                z = zc / 100.0
                uv, zz = o.uv(np.array([[c[0], c[1], z]]) + np.stack([-right, right]))
                if (zz <= 0).any() or not np.isfinite(uv).all():
                    continue
                p0, p1 = o._px(uv[0]), o._px(uv[1])
                strong = zc % 5 == 0
                cv2.line(guide, p0, p1, (150, 150, 150) if strong else (95, 95, 95), 1, cv2.LINE_AA)
                if strong:
                    labels.append((f"z {zc} cm", (4, p0[1] - 3)))
            o.img = (0.6 * o.img + 0.4 * guide).astype(np.uint8)
            o.img[np.isfinite(Zp)] = img[np.isfinite(Zp)]
            for s, at in labels:
                _text(o.img, s, at, (190, 190, 190), 0.4)
        for V, F, colors, col, label, T_tcp, is_finger, cross in self._ghost_draw:
            cover_all = np.zeros((H, W), dtype=bool)
            for faces, a_front, a_back in ((~is_finger, 0.25, 0.10), (is_finger, 0.60, 0.20)):
                if not faces.any():
                    continue
                rgb, Z = _raster(V, F[faces], colors[faces], K, T_cam, H, W, near=0.02)
                cover = np.isfinite(Z)
                front = cover & (Z <= Zp + 0.002)
                back = cover & ~front
                im = o.img.astype(np.float32)
                im[front] = im[front] * (1 - a_front) + rgb[front] * a_front
                im[back] = im[back] * (1 - a_back) + rgb[back] * a_back
                o.img = im.astype(np.uint8)
                cover_all |= cover
            _outline_and_mark(o, cover_all, T_tcp, col, label, cross=cross)
        for g in self.ghosts:
            if g.get("jaw_box") is not None:
                _box_edges(o, g["jaw_box"], BETWEEN)
        for name, a, kw in self._marks:
            getattr(o, name)(*a, **kw)
        o.img, _, left = o._labelled()
        px_per_m = f / dist
        L = int(round(0.02 * px_per_m))
        cv2.line(o.img, (W - 14 - L, H - 14), (W - 14, H - 14), (230, 230, 230), 2)
        _text(o.img, "2 cm", (W - 14 - L, H - 20), (230, 230, 230), 0.4)
        R = T_cam[:3, :3]
        for i, colr in enumerate(("red", "green", "blue")):
            dvec = R[:, i][:2]
            if np.linalg.norm(dvec) < 1e-3:
                cv2.circle(o.img, (30, H - 30), 3, COLORS[colr], -1)
                continue
            end = (int(30 + 22 * dvec[0] / max(float(np.linalg.norm(dvec)), 0.35)),
                   int(H - 30 + 22 * dvec[1] / max(float(np.linalg.norm(dvec)), 0.35)))
            cv2.arrowedLine(o.img, (30, H - 30), end, COLORS[colr], 2, cv2.LINE_AA, tipLength=0.25)
            _text(o.img, "xyz"[i], (end[0] + 2, end[1] + 4), COLORS[colr], 0.4)
        _text(o.img, title, (6, 16), (255, 255, 255), 0.45)
        for i, line in enumerate(_wrap("too dense to label: " + ", ".join(left), W - 12, 0.4) if left else ()):
            _text(o.img, line, (6, 32 + 14 * i), (255, 255, 255), 0.4)
        cv2.rectangle(o.img, (0, 0), (W - 1, H - 1), (70, 70, 70), 1)
        return o.img

    def render(self, views=None, legend: bool = True) -> np.ndarray:
        if self.center is None:
            pts = [self._point(a[0], kw.get("frame", "world")) for n, a, kw in self._marks
                   if n in ("point", "pose") and a]
            if not pts:
                raise ValueError("View3D needs center= (or a ghost or point)")
            self.center = np.mean(pts, axis=0)
        if views is None:
            views = ["jaws", "along", "top", "iso"] if self._gripper_axes() is not None else [
                "front", "left", "top", "iso"]
        views = [views] if isinstance(views, str) else list(views)
        groups = []
        for P, C, size in self._groups():
            between = np.zeros(len(P), dtype=bool)
            for g in self.ghosts:
                if g.get("jaw_box") is not None:
                    between |= _between(P, g["jaw_box"])[0]
            if between.any():
                C = C.copy()
                C[between] = BETWEEN
            groups.append((P, C, size))
        tiles = [self._render_one(v, groups) for v in views]
        W, H = self.size
        cols = 1 if len(tiles) == 1 else (2 if len(tiles) <= 4 else 3)
        rows = -(-len(tiles) // cols)
        out = np.zeros((rows * H, cols * W, 3), np.uint8)
        for i, t in enumerate(tiles):
            out[(i // cols) * H:(i // cols + 1) * H, (i % cols) * W:(i % cols + 1) * W] = t
        if not legend:
            return out
        leg = self.legend + [(f"point cloud: {', '.join(self.frames) or 'none'}; red: behind surface; "
                              "pink: between jaws", (170, 170, 170))]
        leg = [(part, col) for s, col in leg for part in _wrap(s, out.shape[1] - 12, 0.45)]
        lh = 20
        band = np.zeros((lh * len(leg) + 8, out.shape[1], 3), np.uint8)
        band[:] = (20, 20, 24)
        for i, (s, col) in enumerate(leg):
            _text(band, s, (6, lh * (i + 1)), col, 0.45)
        return np.concatenate([band, out], axis=0)

    def show(self, name: str, views=None, note: str | None = None, quiet: bool = False) -> str:
        return show(name, self.render(views), note=note, quiet=quiet)
