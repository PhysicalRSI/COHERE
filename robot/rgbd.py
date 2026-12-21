"""RGB-D frames, depth decoding, ROI cropping, and 3D point-cloud projection (aligned with fast-RUA).

    from robot import rgbd
    frames = rgbd.grab("arm_pair", ["cam_head", "cam_left_wrist"])   # {name: Frame}
    f = frames["cam_head"]                                         # f.rgb, f.depth (m), f.K (3x3), f.T (4x4), f.t
    pts_world = f.points(mask)                                     # N x 3 world points (m)
    pts_left  = f.points(mask, frame="left")                       # N x 3 in left arm's base frame (m)
    p = f.pixel_xyz(320, 240, frame="left")                        # median 3D point around pixel (u, v)

Frame fields mirror fast-RUA's ``robot.Frame``:
* ``rgb``: H x W x 3 uint8 in RGB order.
* ``depth``: H x W float32 metres along camera optical +z (0 where no reading), or None.
* ``K``: 3 x 3 float64 intrinsics matrix (automatically shifted when ``roi=[u0, v0, u1, v1]`` is given), or None.
* ``T``: 4 x 4 float64 camera pose ``world <- optical`` (+z forward, +x right, +y down), or None (``pose_error`` says why).
* ``t``: observation wall-clock timestamp.
* ``roi``: ``[u0, v0, u1, v1]`` crop box on the original image, or None.
* ``depth_error``: why ``depth`` is None when depth was asked for (the daemon's "STALE: ..." reason, a depth frame not
  aligned to the color image, no depth on this camera), else None.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from . import geometry as geo
from .client import CAMERAS, Bridge, RobotError, endpoints


NO_DEPTH = "this camera has no depth"      # the device reports none for it (its depth_error ends so)


def _cv2():
    import cv2
    return cv2


def decode_rgb(source) -> np.ndarray:
    """JPEG/PNG bytes, Path/str, or ndarray -> H x W x 3 uint8 RGB."""
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        return np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
    data = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
    try:
        cv2 = _cv2()
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("cv2.imdecode returned None")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            return np.ascontiguousarray(np.asarray(im.convert("RGB")), dtype=np.uint8)


def decode_depth(source, depth_scale: float = 0.001) -> np.ndarray:
    """16-bit PNG bytes/path (mm by default) or ndarray -> H x W float32 metres (0 where invalid)."""
    if isinstance(source, np.ndarray):
        arr = source
    else:
        data = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
        try:
            cv2 = _cv2()
            arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise ValueError("cv2.imdecode returned None for depth PNG")
        except Exception:
            from PIL import Image
            with Image.open(io.BytesIO(data)) as im:
                arr = np.asarray(im)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D depth image, got shape {arr.shape}")
    if arr.dtype.kind == "f":
        out = arr.astype(np.float32, copy=True)
        out[~np.isfinite(out) | (out < 0)] = 0.0
        return out
    return (arr.astype(np.float32) * float(depth_scale))


def encode_depth_png(depth_m: np.ndarray, depth_scale: float = 0.001) -> bytes:
    """Float metres (or uint16) 2D depth -> 16-bit PNG bytes."""
    arr = np.asarray(depth_m)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"expected non-empty 2D depth image, got shape {arr.shape}")
    if arr.dtype == np.uint16:
        u16 = arr
    else:
        f = arr.astype(np.float64)
        scaled = np.where(np.isfinite(f) & (f > 0), f / float(depth_scale), 0.0)
        u16 = np.clip(np.round(scaled), 0, 65535).astype(np.uint16)
    cv2 = _cv2()
    ok, buf = cv2.imencode(".png", u16)
    if not ok:
        raise ValueError("PNG encoding failed for depth image")
    return buf.tobytes()


def _projection(metadata, shape):
    """Scale the device's optical projection to the decoded RGB dimensions."""
    intr = geo.frame_intrinsics(metadata)
    if intr is None:
        return None, None
    sx, sy = shape[1] / intr["width"], shape[0] / intr["height"]
    K = np.array([[intr["fx"] * sx, 0, intr["cx"] * sx],
                  [0, intr["fy"] * sy, intr["cy"] * sy], [0, 0, 1]], dtype=np.float64)
    return K, intr.get("dist_coeffs")


def has_distortion(dist) -> bool:
    """True when ``dist`` contains at least one non-zero distortion coefficient."""
    if dist is None:
        return False
    arr = np.asarray(dist, dtype=np.float64)
    return bool(arr.size and np.any(np.abs(arr) > 1e-12))


def unproject_pixels(u, v, K, dist=None) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates ``(u, v)`` -> normalized optical camera coords ``(xn, yn)`` (with OpenCV distortion)."""
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    if not has_distortion(dist):
        return (u_arr - K[0, 2]) / K[0, 0], (v_arr - K[1, 2]) / K[1, 1]
    cv2 = _cv2()
    shape = u_arr.shape
    pts = np.stack([u_arr.reshape(-1), v_arr.reshape(-1)], axis=1).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, K, np.asarray(dist, dtype=np.float64).reshape(-1)).reshape(-1, 2)
    return und[:, 0].reshape(shape), und[:, 1].reshape(shape)


def project_camera(C, K, dist=None) -> tuple[np.ndarray, np.ndarray]:
    """N x 3 optical camera-frame points -> ``(uv N x 2, optical z N)`` (applying OpenCV Brown-Conrady distortion)."""
    C = np.asarray(C, dtype=np.float64).reshape(-1, 3)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    z = C[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = C[:, 0] / z
        y = C[:, 1] / z
    if has_distortion(dist):
        d = np.asarray(dist, dtype=np.float64).reshape(-1)
        k1 = float(d[0]) if len(d) > 0 else 0.0
        k2 = float(d[1]) if len(d) > 1 else 0.0
        p1 = float(d[2]) if len(d) > 2 else 0.0
        p2 = float(d[3]) if len(d) > 3 else 0.0
        k3 = float(d[4]) if len(d) > 4 else 0.0
        with np.errstate(over="ignore", invalid="ignore"):
            r2 = x * x + y * y
            r4 = r2 * r2
            r6 = r4 * r2
            num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
            dnum = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r4 + 7.0 * k3 * r6
            if len(d) >= 8:
                denom = 1.0 + float(d[5]) * r2 + float(d[6]) * r4 + float(d[7]) * r6
                radial = num / denom
                valid = (z > 0) & np.isfinite(r2) & (r2 <= 25.0) & (denom > 0.1) & (radial > 0.1)
            else:
                radial = num
                # Guard against Brown-Conrady polynomial fold-over outside the camera FOV (dr_d/dr <= 0)
                valid = (z > 0) & np.isfinite(r2) & (r2 <= 25.0) & (radial > 0.1) & (dnum > 0.1)
            xd = np.where(valid, x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x), np.nan)
            yd = np.where(valid, y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y, np.nan)
        x, y = xd, yd
    u = K[0, 0] * x + K[0, 2]
    v = K[1, 1] * y + K[1, 2]
    return np.stack([u, v], axis=1), z


class Frame:
    """One camera observation (RGB, optional aligned depth, intrinsics K, optional distortion, world <- optical T)."""

    def __init__(self, rgb, depth=None, K=None, T=None, *, t=None, roi=None, name: str = "",
                 dist=None, pose_error: str | None = None, geometry: geo.RobotGeometry | None = None,
                 depth_error: str | None = None):
        self.name = str(name)
        self.rgb = None if rgb is None else np.ascontiguousarray(rgb, dtype=np.uint8)
        self.depth = None if depth is None else np.ascontiguousarray(depth, dtype=np.float32)
        self.K = None if K is None else np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.dist = None if dist is None else np.asarray(dist, dtype=np.float64).reshape(-1)
        self.T = None if T is None else np.asarray(T, dtype=np.float64).reshape(4, 4)
        self.pose_error = pose_error
        self.depth_error = depth_error
        self.t = None if t is None else float(t)
        self.roi = None if roi is None else [int(v) for v in roi]
        self.geometry = geometry

    @property
    def shape(self):
        if self.rgb is not None:
            return self.rgb.shape[:2]
        if self.depth is not None:
            return self.depth.shape[:2]
        return (0, 0)

    def crop(self, roi) -> "Frame":
        """Crop to pixel box ``[u0, v0, u1, v1]`` and shift ``K`` to match (same convention as fast-RUA)."""
        if roi is None:
            return self
        H, W = self.shape
        u0, v0, u1, v1 = (int(round(v)) for v in roi)
        u0, v0 = max(0, min(W, u0)), max(0, min(H, v0))
        u1, v1 = max(u0, min(W, u1)), max(v0, min(H, v1))
        if u1 <= u0 or v1 <= v0:
            raise ValueError(f"empty roi {roi} for image {W}x{H}")
        rgb = None if self.rgb is None else self.rgb[v0:v1, u0:u1].copy()
        depth = None if self.depth is None else self.depth[v0:v1, u0:u1].copy()
        K = None
        if self.K is not None:
            K = self.K.copy()
            K[0, 2] -= u0
            K[1, 2] -= v0
        base_u, base_v = (self.roi[0], self.roi[1]) if self.roi else (0, 0)
        return Frame(rgb, depth, K, None if self.T is None else self.T.copy(), t=self.t,
                     roi=[base_u + u0, base_v + v0, base_u + u1, base_v + v1],
                     name=self.name, dist=None if self.dist is None else self.dist.copy(),
                     pose_error=self.pose_error, geometry=self.geometry, depth_error=self.depth_error)

    def _transform_points(self, P_world: np.ndarray, frame: str) -> np.ndarray:
        if frame == "world":
            return P_world
        if frame not in ("left", "right"):
            raise ValueError(f"frame must be 'world', 'left' or 'right' (got {frame!r})")
        if self.geometry is None:
            raise ValueError("Arm-base transforms are unavailable")
        T_inv = np.asarray(geo.mat34_to_4x4(self.geometry.arm_bases_inv[frame]), dtype=np.float64)
        return P_world @ T_inv[:3, :3].T + T_inv[:3, 3]

    def _to_world_points(self, P: np.ndarray, frame: str) -> np.ndarray:
        if frame == "world":
            return P
        if frame not in ("left", "right"):
            raise ValueError(f"frame must be 'world', 'left' or 'right' (got {frame!r})")
        if self.geometry is None:
            raise ValueError("Arm-base transforms are unavailable")
        T = np.asarray(geo.mat34_to_4x4(self.geometry.arm_base(frame)), dtype=np.float64)
        return P @ T[:3, :3].T + T[:3, 3]

    def _check_geometry(self, need_depth: bool = True):
        if need_depth and self.depth is None:
            raise ValueError(f"camera {self.name or '?'} has no depth frame: "
                             + (self.depth_error or "grabbed without depth, use rgbd.grab(..., depth=True)"))
        if self.K is None:
            raise ValueError(f"camera {self.name or '?'} has no intrinsics K")
        if self.T is None:
            raise ValueError(f"camera {self.name or '?'} has no known pose T"
                             + (f": {self.pose_error}" if self.pose_error else ""))

    def points(self, mask=None, stride: int = 1, frame: str = "world",
               min_depth: float = 0.02, max_depth: float = 5.0) -> np.ndarray:
        """Unproject depth pixels (optionally where ``mask`` is True) -> N x 3 float64 in ``frame`` (metres)."""
        self._check_geometry(need_depth=True)
        H, W = self.depth.shape
        if mask is None:
            v, u = np.mgrid[0:H:stride, 0:W:stride].reshape(2, -1)
        else:
            m = np.asarray(mask, dtype=bool)
            if m.shape != (H, W):
                raise ValueError(f"mask shape {m.shape} does not match depth shape {(H, W)}")
            v, u = np.nonzero(m)
        if not len(u):
            return np.zeros((0, 3), dtype=np.float64)
        z = self.depth[v, u].astype(np.float64)
        ok = np.isfinite(z) & (z > min_depth) & (z < max_depth)
        if not ok.any():
            return np.zeros((0, 3), dtype=np.float64)
        u, v, z = u[ok], v[ok], z[ok]
        xn, yn = unproject_pixels(u, v, self.K, self.dist)
        Pc = np.stack([xn * z, yn * z, z], axis=1)
        Pw = Pc @ self.T[:3, :3].T + self.T[:3, 3]
        return self._transform_points(Pw, frame)

    def pixel_xyz(self, u: int | float, v: int | float, win: int = 2, frame: str = "world",
                  min_depth: float = 0.02, max_depth: float = 5.0, mask=None) -> np.ndarray | None:
        """3D position of pixel ``(u, v)`` using the median valid depth in a ``(2*win+1)`` patch; None if no depth.

        When ``mask`` (H x W bool) is given, prefer valid depths inside ``mask`` so boundary corners do not snap to
        the background behind an object's edge.
        """
        if self.depth is None or self.K is None or self.T is None:
            return None
        H, W = self.depth.shape
        ui, vi = int(round(float(u))), int(round(float(v)))
        if not (0 <= ui < W and 0 <= vi < H):
            return None
        v0, v1 = max(0, vi - win), min(H, vi + win + 1)
        u0, u1 = max(0, ui - win), min(W, ui + win + 1)
        patch = self.depth[v0:v1, u0:u1].astype(np.float64)
        ok = np.isfinite(patch) & (patch > min_depth) & (patch < max_depth)
        if mask is not None:
            m_patch = np.asarray(mask, dtype=bool)[v0:v1, u0:u1]
            if (ok & m_patch).any():
                ok = ok & m_patch
        if not ok.any():
            return None
        z = float(np.median(patch[ok]))
        xn, yn = unproject_pixels(np.array([float(u)]), np.array([float(v)]), self.K, self.dist)
        pw = (self.T @ np.array([float(xn[0]) * z, float(yn[0]) * z, z, 1.0]))[:3]
        return self._transform_points(pw[None, :], frame)[0]

    def uv(self, points, frame: str = "world") -> tuple[np.ndarray, np.ndarray]:
        """Project 3D points (3, N x 3, or 4x4 poses) in ``frame`` -> ``(pixels N x 2, optical z N)``."""
        self._check_geometry(need_depth=False)
        P = np.asarray(points, dtype=np.float64)
        if P.ndim == 2 and P.shape == (4, 4):
            P = P[None]
        if P.ndim == 3:
            P = P[:, :3, 3]
        P = np.atleast_2d(P)[:, :3]
        Pw = self._to_world_points(P, frame)
        T_cam = np.linalg.inv(self.T)
        C = Pw @ T_cam[:3, :3].T + T_cam[:3, 3]
        return project_camera(C, self.K, self.dist)


def _attach_session(robot):
    from tools import _common
    robot = _common.pick_robot(robot)
    state = _common.read_state(robot)
    if not _common.daemon_alive(state):
        raise RobotError(0, f"{robot} has no live session daemon")
    return robot, _common.attach(robot, state)


def _aligned_depth(cam, dep, rgb, why, meta):
    """-> (depth, None) for a depth frame on the color image's pixel grid, else (None, the reason there is none).

    A depth frame of another size is not aligned to the color image (the device's depth-to-color alignment did not
    run): its pixels and the color intrinsics K do not match, so it is refused rather than resized.
    """
    if dep is not None and dep.shape[:2] != rgb.shape[:2]:
        return None, (f"{cam}: the depth frame ({dep.shape[1]}x{dep.shape[0]}) is not aligned to the color image "
                      f"({rgb.shape[1]}x{rgb.shape[0]}); refused")
    if dep is not None:
        return dep, None
    if why:
        return None, why
    if isinstance(meta, dict) and not meta.get("has_depth", True):
        return None, f"{cam}: {NO_DEPTH}"
    return None, f"{cam}: no depth frame in this observation"


def _frame(cam, rgb, depth, timestamp, metadata, geometry, joints, tcp_poses, depth_error, roi):
    K, dist = _projection(metadata, rgb.shape)
    T34, error = geometry.camera_pose(cam, joints=joints, tcp_poses=tcp_poses)
    T = np.asarray(geo.mat34_to_4x4(T34), dtype=np.float64) if T34 is not None else None
    frame = Frame(rgb, depth, K, T, t=timestamp, name=cam, dist=dist, pose_error=error, geometry=geometry,
                  depth_error=depth_error)
    box = roi.get(cam) if isinstance(roi, dict) else roi
    return frame.crop(box) if box is not None else frame


def frames_from_obs(obs: dict, robot: str, *, names=None, depth: bool = True, roi=None,
                    session=None, geometry: geo.RobotGeometry | None = None) -> dict[str, Frame]:
    """Build ``{camera: Frame}`` from a daemon ``obs`` dict (reading files or fetching from ``session``)."""
    geometry = geometry or geo.for_robot(robot)
    cams = list(names) if names is not None else list(obs.get("cameras") or CAMERAS)
    arms = obs.get("arms") or {}
    joints = {s: arms[s]["joints"] for s in ("left", "right")
              if isinstance((arms.get(s) or {}).get("joints"), list) and len(arms[s]["joints"]) == 6}
    tcp_poses = {s: arms[s]["pose"] for s in ("left", "right")
                 if isinstance((arms.get(s) or {}).get("pose"), list) and len(arms[s]["pose"]) == 7}
    cam_meta = obs.get("camera_meta") or {}
    images = obs.get("images") or {}
    depths = obs.get("depths") or {}
    seq = obs.get("seq")
    out = {}
    for cam in cams:
        rgb = None
        if cam in images and images[cam] and Path(images[cam]).is_file():
            rgb = decode_rgb(images[cam])
        elif session is not None and seq is not None:
            try:
                rgb = decode_rgb(session.api("GET", f"/obs/{seq}/{cam}.jpg", raw=True))
            except RobotError:
                pass
        if rgb is None:
            continue
        dep, depth_error = None, None
        live_meta = dict(cam_meta[cam]) if isinstance(cam_meta, dict) and isinstance(cam_meta.get(cam), dict) else None
        if depth:
            # Device depth PNGs use millimetres.
            if cam in depths and depths[cam] and Path(depths[cam]).is_file():
                dep = decode_depth(depths[cam])
            elif session is not None and seq is not None and cam in (obs.get("depth_urls") or {}):
                try:
                    dep = decode_depth(session.api("GET", f"/obs/{seq}/{cam}_depth.png", raw=True))
                except RobotError:
                    pass
            # no live depth fallback: it would not match this obs's RGB and arm poses (observe(depth=True) instead)
            dep, depth_error = _aligned_depth(cam, dep, rgb, (obs.get("depth_error") or {}).get(cam), live_meta)
        out[cam] = _frame(cam, rgb, dep, obs.get("time"), live_meta, geometry, joints, tcp_poses, depth_error, roi)
    return out


def grab(robot: str | None = None, names=None, *, depth: bool = True, roi=None, session=None,
         obs: dict | None = None, geometry: geo.RobotGeometry | None = None,
         wait_s: float = 10.0, after: int | None = None, read_only: bool = False) -> dict[str, Frame]:
    """Grab RGB-D ``{camera: Frame}`` (aligned with fast-RUA's ``r.cameras(names, depth=True, roi=None)``).

    * ``depth=True`` (the default): the
      daemon takes a fresh snapshot with depth; ``depth=False``: the latest snapshot's RGB only (no depth, faster).
    * Default: uses ``session`` (or attaches to ``robot``'s live session daemon).
    * ``obs``: builds frames from an already-fetched observation dict.
    * ``read_only=True``: reads ``/state``, ``/preview``, and ``/camera/depth/<cam>`` straight from the
      configured backend without needing an active session daemon.
    """
    cams = tuple(names) if names is not None else CAMERAS
    if obs is not None:
        if robot is None:
            robot = obs.get("robot") or "default"
        return frames_from_obs(obs, robot, names=cams, depth=depth, roi=roi, session=session, geometry=geometry)
    if read_only and session is None:
        if not robot:
            raise ValueError("read_only=True requires robot=<station name>")
        return _grab_bridge(robot, cams, depth=depth, roi=roi, geometry=geometry)
    if session is None:
        robot, session = _attach_session(robot)
    else:
        robot = robot or session.robot
    obs = session.observe(after=after, wait=wait_s, cameras=cams, depth=depth)
    return frames_from_obs(obs, robot, names=cams, depth=depth, roi=roi, session=session, geometry=geometry)


def _grab_bridge(robot: str, cams, *, depth: bool = True, roi=None, geometry=None) -> dict[str, Frame]:
    """Read-only RGB-D grab directly via the station console bridge (no session daemon required)."""
    from .daemon import parse_preview
    from .motion import tcp_pose
    ep = endpoints(robot)
    bridge_url = ep["bridge_url"]
    bridge = Bridge(bridge_url, ep["token_file"], timeout=5.0)
    state = bridge.request("GET", "/state", timeout=5.0)
    jpegs = parse_preview(bridge.request("GET", "/preview", timeout=5.0, raw=True))
    geometry = geometry or geo.for_robot(robot)
    native = state.get("state") or {}
    joints = {s: [float(v) for v in native[s + "_arm_joint_state"]] for s in ("left", "right")
              if isinstance(native.get(s + "_arm_joint_state"), list) and len(native[s + "_arm_joint_state"]) == 6}
    tcp_poses = {}
    for s in ("left", "right"):
        try:
            p, _ = tcp_pose((state.get("tcp") or {})[s])
            tcp_poses[s] = p
        except (KeyError, TypeError, ValueError):
            pass
    live = (state.get("cameras") or {}).get("live") or {}
    out = {}
    for cam in cams:
        if cam not in jpegs:
            continue
        rgb = decode_rgb(jpegs[cam])
        dep, depth_error = None, None
        meta = live.get(cam) if isinstance(live, dict) else None
        if depth:
            why = None
            if isinstance(meta, dict) and meta.get("has_depth"):
                try:
                    dep = decode_depth(bridge.request("GET", f"/camera/depth/{cam}", timeout=3.0, raw=True))  # mm
                except RobotError as error:
                    why = f"{cam}: {error.message}"
            dep, depth_error = _aligned_depth(cam, dep, rgb, why, meta)
        out[cam] = _frame(cam, rgb, dep, state.get("server_time"), meta, geometry, joints, tcp_poses, depth_error, roi)
    return out


def hsv_mask(rgb: np.ndarray, hsv_range: dict) -> np.ndarray:
    """OpenCV HSV mask (H in 0..179, S in 0..255, V in 0..255).

    Supports hue wrap-around when ``h[0] > h[1]`` (e.g. red: ``{"h": [170, 12], "s": [100, 255], "v": [50, 255]}``).
    """
    cv2 = _cv2()
    hsv = cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2HSV)
    h_lo, h_hi = hsv_range.get("h", (0, 179))
    s_lo, s_hi = hsv_range.get("s", (0, 255))
    v_lo, v_hi = hsv_range.get("v", (0, 255))
    if h_lo <= h_hi:
        hm = (hsv[..., 0] >= h_lo) & (hsv[..., 0] <= h_hi)
    else:
        hm = (hsv[..., 0] >= h_lo) | (hsv[..., 0] <= h_hi)
    return hm & (hsv[..., 1] >= s_lo) & (hsv[..., 1] <= s_hi) & (hsv[..., 2] >= v_lo) & (hsv[..., 2] <= v_hi)


def hsv_components(rgb: np.ndarray, hsv_range: dict, min_px: int):
    """The connected components of ``hsv_mask`` of at least ``min_px`` pixels, largest first: (bbox_uv [u0, v0, u1,
    v1], mask) each (measure_3d, the hsv_3d hook)."""
    cv2 = _cv2()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(hsv_mask(rgb, hsv_range).astype(np.uint8))
    for i in sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA]):
        if stats[i, cv2.CC_STAT_AREA] < min_px:
            return
        x, y, w, h = (int(v) for v in stats[i, :4])
        yield [x, y, x + w, y + h], labels == i


def region_summary(P_world: np.ndarray, geometry: geo.RobotGeometry) -> dict:
    """World points -> ``{"n", side: {"center", "lo", "hi"}}`` in both arm base frames: the per-axis median and 5% /
    95% quantiles (measure_3d's box / components, the hsv_3d hook)."""
    P = np.asarray(P_world, dtype=np.float64).reshape(-1, 3)
    out = {"n": int(len(P))}
    for side in ("left", "right") if len(P) else ():
        T = np.asarray(geo.mat34_to_4x4(geometry.arm_bases_inv[side]), dtype=np.float64)
        lo, center, hi = np.quantile(P @ T[:3, :3].T + T[:3, 3], [0.05, 0.5, 0.95], axis=0).round(4).tolist()
        out[side] = {"center": center, "lo": lo, "hi": hi}
    return out


def summarise_points(P_world: np.ndarray, geometry: geo.RobotGeometry) -> dict:
    """10% / 50% / 90% quantiles & extent in world and both arms' base frames (as in fast-RUA playbook)."""
    P = np.asarray(P_world, dtype=np.float64).reshape(-1, 3)
    if not len(P):
        return {"n_points": 0, "world": None, "left_base": None, "right_base": None}

    def pack(arr):
        qs = np.quantile(arr, [0.1, 0.5, 0.9], axis=0)
        return {"q10": np.round(qs[0], 4).tolist(), "q50": np.round(qs[1], 4).tolist(),
                "q90": np.round(qs[2], 4).tolist(), "extent_m": np.round(qs[2] - qs[0], 4).tolist()}

    out = {"n_points": int(len(P)), "world": pack(P)}
    for side in ("left", "right"):
        T_inv = np.asarray(geo.mat34_to_4x4(geometry.arm_bases_inv[side]), dtype=np.float64)
        Ps = P @ T_inv[:3, :3].T + T_inv[:3, 3]
        out[f"{side}_base"] = pack(Ps)
    return out
