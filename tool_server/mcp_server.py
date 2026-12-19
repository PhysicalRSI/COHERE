"""COHERE stdio MCP server for motion, observation and tool discovery.

The server connects to an existing session. Motion calls enter the robot's
action queue. Perception and lookup calls return synchronously. See README.md
for role filters, report delivery and the extension contract.
"""
from __future__ import annotations

import base64
import inspect
from io import BytesIO
import itertools
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parent.parent
TOOLS_ROOT = Path(os.environ.get("COHERE_TOOLS_ROOT") or REPO).resolve()   # whose tools/; robot/ is always the repo's
sys.path[:0] = [str(p) for p in dict.fromkeys((TOOLS_ROOT, REPO))]

import anyio  # noqa: E402
import jsonschema  # noqa: E402
from mcp import types  # noqa: E402
from mcp.server.lowlevel import Server  # noqa: E402
from mcp.server.stdio import stdio_server  # noqa: E402
from mcp.server.subscriptions import InMemorySubscriptionBus, ListenHandler, ToolsListChanged  # noqa: E402

from robot import audio, reach  # noqa: E402
from robot.__main__ import daemon_exit, emergency_stop as stop_device  # noqa: E402
from robot.client import CAMERAS, RobotError, end_result, run_refusal  # noqa: E402
from tool_server import action_queue, lookup  # noqa: E402
from tool_server.registry import REGISTRY_LOCK, discover_skills, load_skill as load_skill, tools_root  # noqa: E402
from tool_server.schema import CONTEXT, tool_schema  # noqa: E402
from tools import _common  # noqa: E402
from tools._common import SkillError  # noqa: E402

PERCEPTION_3D = ("geometry", "measure_3d", "preview_grasp")


def instructions(names):
    """The server instructions for a client that lists the tools ``names``: only what those tools need (an S2 role
    with observe / status hears nothing of the action queue or the 3D tools)."""
    motion = any(name in MOTION or name == "queue" for name in names)
    perception = [name for name in PERCEPTION_3D if name in names]
    codes = ("NO_SESSION, " + ("ARM_BUSY, IK_REJECTED, COLLISION_RISK, OSCILLATION, CONTACT, NOT_SETTLED, " if motion
                               else "") + "GEOMETRY_UNAVAILABLE, NO_DEPTH, TAKEN_OVER, SESSION_ENDED, ...")
    return "".join((
        "The server requires an existing robot session. ",
        "The reset tool resets both arms inside that session. " if "reset" in names else "",
        "TCP poses use [x, y, z, qw, qx, qy, qz] in metres and a unit quaternion in each arm's base "
        "frame (x forward, y left, z up). Gripper opening ranges from 0 closed to 1 open. ",
        "Motion calls return an action queue id immediately. Each action has a separate terminal report. "
        if motion else "",
        f"3D perception tools ({', '.join(perception)}) use runtime geometry and RGB-D frames. " if perception else "",
        f"Failures include error and error_code ({codes}). "
        "TAKEN_OVER or SESSION_ENDED ends control authority. Do not issue further robot calls."))


# COHERE_TOOLS_ONLY (comma-separated tool names; unset = all): the only tools this server lists and runs (coevolve gives
# its S2 roles their FIXED_TOOLS: a client then shows the model only the tools it may call).
ONLY = frozenset(filter(None, (name.strip() for name in os.environ.get("COHERE_TOOLS_ONLY", "").split(","))))
# COHERE_TOOLS_HIDE (comma-separated tool names): tools this server neither lists nor runs (coevolve: finish_session, which
# only a human may call; its gate would refuse it every time).
HIDE = frozenset(filter(None, (name.strip() for name in os.environ.get("COHERE_TOOLS_HIDE", "").split(","))))
# COHERE_ROBOT (coevolve: the run's robot): tools are listed without robot (it is filled in here); a call naming another
# robot is refused, one naming this robot is fine.  Unset (interactive use): robot as listed, default the only live one.
RUN_ROBOT = os.environ.get("COHERE_ROBOT") or None
MOTION = {}                                   # motion tool name -> (run, plan, input schema): the queue tool's actions
QUEUED_NOTE = (" Queued: the call returns at once with its id (queued), the queue line and planned_end (where the queue "
               f"leaves the arms it moves); it runs after the actions before it (up to {action_queue.MAX_WAITING} wait) "
               "and its end report comes as a message.")
TOP_DROP = ("ok", "robot", "active")          # no result shows these at its top (_agent_view); isError is from ok
STALE_S = 2.0                                 # observe warns (stale) when its snapshot or the state in it is older
MAX_ZOOM_PX = 1280                            # observe(roi): the zoomed crop's long side at most
MIN_COMPONENT_PX = 50                         # measure_3d(hsv_range): components of at least this many pixels,
MAX_COMPONENTS = 8                            # ... the largest this many
PREVIEW_VIEWS = ("jaws", "along", "top", "iso")   # preview_grasp's 3D views (View3D's default with a ghost)
POSE_NOTE_M = 0.005                           # preview_grasp notes a ghost farther than this from its target pose
NO_DEPTH_RGB = (255, 0, 255)                  # observe_depth's preview: pixels with no depth reading
TABLE_MIN_POINTS = 2000                       # ... at least this many depth points there, and on the plane
TABLE_RMS_MM = 3.0                            # ... its rms_mm shown only above this (a rough fit)
ROBOT = {"type": "string", "description": "Robot name. Defaults to the only active session."}


# -- fixed tools -------------------------------------------------------------------------------------------------
def _session(robot):
    """-> (robot, state file, AgentSession) of the robot's live session daemon; SkillError NO_SESSION otherwise."""
    robot = _common.pick_robot(robot)
    state = _common.read_state(robot)
    if not _common.daemon_alive(state):
        last = (state or {}).get("reason")
        raise SkillError(f"{robot} has no live session daemon" + (f" (last session ended: {last})" if last else ""),
                         "NO_SESSION")
    return robot, state, _common.attach(robot, state)


def _pick(values, keys):
    return None if values is None else {k: values.get(k) for k in keys}


def status(robot=None):
    """The session as the agent needs it: the current (or last) action, the measured arms, how the session ended; the
    device phase only when it is not ready."""
    _, _, session = _session(robot)
    s = session.status()
    action = _pick(s.get("current_action"), ("state", "arms", "grippers", "settled", "gripper_stalled", "residual",
                                              "note", "error"))
    if action is not None and not action["grippers"]:
        del action["grippers"]
    if action is not None and action["error"]:
        action["error"] = _common.clean(action["error"])
    phase = (s.get("device") or {}).get("phase")
    return {"ok": True, "current_action": action, "measured": s.get("measured"),
            **({"device": phase} if phase not in (None, "ready") else {}),
            "ended": _pick(s.get("ended"), ("reason", "kind"))}


def listen(robot=None, duration_s=None, background=False, clip_id=None, return_audio=False):
    """The model gets measurements and a JPEG. Audio-capable interactive MCP clients can request WAV too."""
    _, _, session = _session(robot)
    if clip_id is not None and (duration_s is not None or background):
        raise SkillError("Read an existing recording with clip_id alone.")
    if background and return_audio:
        raise SkillError("Request audio when reading the finished clip.")
    meta, wav = session.listen(duration_s, background=background, clip_id=clip_id)
    if wav is None:
        return meta, {}
    from tool_server.acoustics import analyze
    stats, jpeg = analyze(wav)
    extra = [types.AudioContent(type="audio", data=base64.b64encode(wav).decode(), mime_type="audio/wav")] \
        if return_audio else []
    return {**meta, **stats}, {"Microphone waveform and spectrogram": jpeg}, extra


def observe(robot=None, cams=CAMERAS, roi=None, scale=None):
    if roi is not None:
        return _zoom(robot, cams, roi, 2 if scale is None else scale)
    if scale is not None:
        raise SkillError("scale needs roi (and exactly one camera in cams)")
    _, _, session = _session(robot)
    obs = session.observe(cameras=tuple(cams))
    images = obs.get("images") or {}
    if ONLY and images:                         # S2 (coevolve's A / B) judges by the images alone: no state JSON
        return None, images, []
    arms = {side: {"pose": _common.rounded(arm.get("pose"), 5), "gripper": arm.get("gripper"),
                   "joints": _common.rounded(arm.get("joints"), 4)} for side, arm in (obs.get("arms") or {}).items()}
    out = {"ok": True, "arms": arms, "image_error": obs.get("image_error")}
    stale = "; ".join(f"{what} {age:.1f} s old" for what, age in (("image", obs.get("age_s")),
                                                                  ("state", obs.get("state_age_s")))
                      if isinstance(age, (int, float)) and age > STALE_S)
    if stale:
        out["stale"] = stale
    return out, images, []


def _zoom(robot, cams, roi, scale):
    """observe with roi: that region of one camera's regular (640x480) image, magnified ``scale`` times (lowered so the
    long side stays <= MAX_ZOOM_PX), cut from the device's full-resolution JPEG of the same snapshot through /state's
    ``full.crop`` (the regular image's region of it); without one, the regular image's region upscaled."""
    from PIL import Image
    if len(cams) != 1:
        raise SkillError('roi needs exactly one camera in cams, e.g. cams=["cam_left_wrist"]')
    cam = cams[0]
    _, _, session = _session(robot)
    obs = session.observe(cameras=(cam,), full=(cam,))
    regular = (obs.get("images") or {}).get(cam)
    if regular is None:
        raise SkillError(f"the snapshot has no {cam} image ({obs.get('image_error') or 'unavailable'})", "DAEMON_ERROR")
    with Image.open(regular) as image:
        W, H = image.size
    x0, y0, x1, y1 = (int(round(v)) for v in roi)
    if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
        raise SkillError(f"roi {list(roi)} must be [x0, y0, x1, y1] with 0 <= x0 < x1 <= {W}, 0 <= y0 < y1 <= {H} "
                         f"({cam} image pixels)")
    k = max(1, min(int(scale), MAX_ZOOM_PX // max(x1 - x0, y1 - y0)))
    size = ((x1 - x0) * k, (y1 - y0) * k)
    full, notes = (obs.get("full") or {}).get(cam), []
    mapping = ((obs.get("camera_meta") or {}).get(cam) or {}).get("full") or {}
    try:
        cx, cy, cw, ch = (float(v) for v in mapping["crop"])
        box = (cx + x0 * cw / W, cy + y0 * ch / H, cx + x1 * cw / W, cy + y1 * ch / H)
    except (KeyError, TypeError, ValueError):
        box = None
    if full is None or box is None:
        why = f"the device sent no full-resolution {cam} frame" if full is None else f"/state has no {cam} full.crop"
        notes.append(f"{why}: the {W}x{H} image upscaled")
        full, box = regular, (x0, y0, x1, y1)
    with Image.open(full) as image:
        box = (max(0, box[0]), max(0, box[1]), min(image.width, box[2]), min(image.height, box[3]))   # float slop
        crop = image.convert("RGB").resize(size, Image.Resampling.LANCZOS, box=box)
    output = BytesIO()
    crop.save(output, format="JPEG", quality=90)
    if k < scale:
        notes.append(f"scale lowered to {k}: the long side stays <= {MAX_ZOOM_PX} px")
    label = f"{cam} [{x0}, {y0}, {x1}, {y1}] x{k}"
    if ONLY:                                    # S2: the image alone (its label names the roi and scale)
        return None, {label: output.getvalue()}, []
    out = {"ok": True, "to_image": f"crop (u, v) -> x = {x0} + u / {k}, y = {y0} + v / {k} in the {W}x{H} image"}
    if notes:
        out["note"] = "; ".join(notes)
    return out, {label: output.getvalue()}, []


def observe_depth(robot=None, cam="cam_head"):
    """The device's current depth frame of one camera as a preview: grayscale, near is bright; no reading is magenta."""
    import numpy as np
    from PIL import Image

    _, _, session = _session(robot)
    frame, png = session.observe_depth(cam)
    scale = frame["depth_scale_m"]
    try:
        with Image.open(BytesIO(png), formats=("PNG",)) as image:
            image.thumbnail((640, 480), Image.Resampling.NEAREST)
            depth = np.asarray(image, dtype=np.int64)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise SkillError(f"{cam}: cannot decode the depth PNG: {error}", "DEPTH_INVALID") from None
    valid = depth > 0
    near, far = (int(depth[valid].min()), int(depth[valid].max())) if valid.any() else (0, 0)
    gray = (255 - (depth - near) * 254 // max(far - near, 1)).clip(0, 255).astype(np.uint8)
    preview = np.repeat(gray[..., None], 3, axis=2)
    preview[~valid] = NO_DEPTH_RGB
    output = BytesIO()
    Image.fromarray(preview).save(output, format="JPEG")
    out = {"ok": True,
           "preview": {"near_m": round(near * scale, 3) if near else None,
                       "far_m": round(far * scale, 3) if far else None}}
    return out, {f"{cam} depth (near is bright, no reading is magenta)": output.getvalue()}


def geometry(robot=None):
    """Read the robot geometry and measure the table in the current observation."""
    import numpy as np
    from robot.geometry import for_robot, mat34_to_4x4
    robot, _, session = _session(robot)
    model = for_robot(robot)
    T_wl, T_wr = (np.asarray(mat34_to_4x4(model.arm_base(side))) for side in _common.SIDES)
    T_lr = np.linalg.inv(T_wl) @ T_wr
    out = {"ok": True,
           "right_base_in_left": {"xyz_m": [round(float(v), 3) for v in T_lr[:3, 3]], "rpy_deg": _rpy_deg(T_lr)},
           "gripper": _gripper_geometry(robot, model), **_table(robot, session, model)}
    return out, {}, []


def _rpy_deg(T):
    """Roll, pitch, yaw (deg, 0.1) of a 4x4's rotation R = Rz(yaw) Ry(pitch) Rx(roll)."""
    import math
    R = T[:3, :3]
    return [round(math.degrees(a), 1) for a in (math.atan2(R[2, 1], R[2, 2]), math.asin(max(-1.0, min(1.0, -R[2, 0]))),
                                                math.atan2(R[1, 0], R[0, 0]))]


def _gripper_geometry(robot, model):
    """geometry's ``gripper``: the fingers of the robot's arm model (viz's meshes) in the TCP frame, opening 1."""
    import numpy as np
    from robot import viz
    out = {"max_width_m": round(model.gripper_max_width_m(), 3)}
    try:
        g = viz._posed_arm(robot, model, None, "left", q=[0.0] * 6, grip=1.0, parts="fingers")
    except ValueError:                                  # no arm model for this robot
        return out
    L = viz._in_frame(g["V"], g["info"]["T"])          # x closing, y normal, z approach
    tip = float(L[:, 2].max())
    pads = L[L[:, 2] >= tip - viz.JAW_DEPTH]            # the fingertip parts, as preview_grasp's between-the-jaws box
    pos, neg = pads[pads[:, 0] > 0], pads[pads[:, 0] < 0]
    half_gap = (pos[:, 0].min() - neg[:, 0].max()) / 2
    return {**out, "tips_z_m": round(tip, 3), "finger_length_m": round(tip - float(L[:, 2].min()), 3),
            "finger_thickness_m": round(float(np.abs(L[:, 0]).max() - half_gap), 3),
            "pads_y_m": [round(float(max(pos[:, 1].min(), neg[:, 1].min())), 3),
                         round(float(min(pos[:, 1].max(), neg[:, 1].max())), 3)]}


def _table(robot, session, model):
    """geometry's ``table`` from a fresh head-camera depth frame -> {"table": ...}, or {"table_error"} without one."""
    from robot import rgbd
    try:
        obs = session.observe(wait=5.0, cameras=("cam_head",), depth=True)
        frames = rgbd.frames_from_obs(obs, robot, names=("cam_head",), depth=True, session=session, geometry=model)
        f = frames.get("cam_head")
        action_queue.require_rgbd(f, "cam_head")
    except (SkillError, RobotError) as error:
        return {"table_error": str(error)}
    return {"table": _table_planes(robot, f, obs)}


def _table_planes(robot, f, obs):
    """Estimate the table plane from the current depth points, excluding both arms."""
    import numpy as np
    from robot import viz
    from robot.geometry import mat34_to_4x4
    model, (H, W) = f.geometry, f.shape
    drop = viz._arms_now_mask(robot, model, obs, f.K, np.linalg.inv(f.T), H, W, dist=f.dist)
    points, _, _ = viz._cloud(f, np.asarray(model.table_box()).T, drop)
    table = {}
    for side in _common.SIDES:
        T = np.asarray(mat34_to_4x4(model.arm_bases_inv[side]))
        table[side] = _table_plane(points @ T[:3, :3].T + T[:3, 3])
    return table


def _table_plane(Q, iterations=300, tol=0.004):
    """RANSAC (inliers within ``tol``, planes within 20 deg of level) then least squares on the inliers, so objects on
    the table do not bias it -> {z_m, slope} at the base origin (+ rms_mm above TABLE_RMS_MM), or {"error"}."""
    import numpy as np
    if len(Q) < TABLE_MIN_POINTS:
        return {"error": f"{len(Q)} depth points in front of it (fewer than {TABLE_MIN_POINTS})"}
    rng = np.random.default_rng(0)
    Q = Q[rng.choice(len(Q), min(len(Q), 20000), replace=False)]
    best = None
    for _ in range(iterations):
        a, b, c = Q[rng.choice(len(Q), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = float(np.linalg.norm(n))
        if norm < 1e-12 or abs(n[2]) < 0.94 * norm:
            continue
        inliers = np.abs((Q - a) @ (n / norm)) < tol
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None or best.sum() < TABLE_MIN_POINTS:
        return {"error": f"no level plane with {TABLE_MIN_POINTS} points in front of it"}
    Q = Q[best]
    A = np.c_[Q[:, 0], Q[:, 1], np.ones(len(Q))]
    coef = np.linalg.lstsq(A, Q[:, 2], rcond=None)[0]
    rms_mm = round(1000 * float(np.sqrt(np.mean((Q[:, 2] - A @ coef) ** 2))), 1)
    return {"z_m": round(float(coef[2]), 4), "slope": [round(float(v), 3) for v in coef[:2]],
            **({"rms_mm": rms_mm} if rms_mm > TABLE_RMS_MM else {})}


def measure_3d_tool(cam="cam_head", robot=None, pixels=None, box=None, hsv_range=None, return_image=False):
    """Pixels / a box / hsv components of one fresh RGB-D frame -> 3D in both arm base frames.  ``box`` and
    ``hsv_range`` are independent and use every valid depth point (no table filter)."""
    import numpy as np
    from robot import rgbd, viz
    from robot.geometry import mat34_to_4x4
    if pixels is None and box is None and hsv_range is None:
        raise SkillError("give at least one of pixels, box, or hsv_range", "INVALID_ARGS")
    robot, _, session = _session(robot)
    obs = session.observe(wait=5.0, cameras=(cam,), depth=True)
    frames = rgbd.frames_from_obs(obs, robot, names=(cam,), depth=True, session=session)
    f = frames.get(cam)
    action_queue.require_rgbd(f, cam, need_depth=True)
    H, W = f.shape
    to_arm = {s: np.asarray(mat34_to_4x4(f.geometry.arm_bases_inv[s])) for s in _common.SIDES}
    for u, v in pixels or ():
        if not (0 <= u < W and 0 <= v < H):
            raise SkillError(f"pixel [{u}, {v}] is outside the {W} x {H} {cam} image")
    if box is not None and not (0 <= box[0] < box[2] <= W and 0 <= box[1] < box[3] <= H):
        raise SkillError(f"box {list(box)} must be [u0, v0, u1, v1] with 0 <= u0 < u1 <= {W}, 0 <= v0 < v1 <= {H} "
                         f"({cam} image pixels)")
    ov = viz.Overlay(cam, frame=f, robot=robot, state=obs, geometry=f.geometry) if return_image else None
    out = {"ok": True}
    found = [f.pixel_xyz(u, v, frame="world") for u, v in pixels or ()]
    if pixels is not None:
        out["pixels"] = {s: [None if pw is None else (to_arm[s][:3, :3] @ pw + to_arm[s][:3, 3]).round(4).tolist()
                             for pw in found] for s in to_arm}
    if box is not None:
        u0, v0, u1, v1 = (int(round(x)) for x in box)
        m = np.zeros((H, W), dtype=bool)
        m[v0:v1, u0:u1] = True
        out["box"] = rgbd.region_summary(f.points(m, frame="world"), f.geometry)
        if ov is not None:
            ov.box(u0, v0, u1, v1, label="box", color="cyan")
    if hsv_range is not None:
        comps = []
        for rank, (bbox, mask) in enumerate(itertools.islice(
                rgbd.hsv_components(f.rgb, hsv_range, MIN_COMPONENT_PX), MAX_COMPONENTS), 1):
            comps.append({"bbox_uv": bbox, **rgbd.region_summary(f.points(mask, frame="world"), f.geometry)})
            if ov is not None:
                ov.mask(mask, color="orange", alpha=0.3)
                ov.box(*bbox, label=f"#{rank}", color="yellow")
        out["components"] = comps
    marked = [(pw, f"p{i}") for i, pw in enumerate(found, 1) if pw is not None]
    if ov is not None and marked:                      # last, in one call: no outline crosses a ring or its label
        ov.point([pw for pw, _ in marked], label=[lab for _, lab in marked], color="yellow")
    extra = [(f"{cam}_measure", viz.encode_jpeg(ov.render()))] if ov is not None else []
    return out, {}, extra


def _ghost_note(info, where):
    """preview_grasp's note on a ghost whose IK failed or missed its target by more than POSE_NOTE_M, else None."""
    if info is None or (info.get("ik_ok") and (info.get("error_m") or 0) <= POSE_NOTE_M):
        return None
    miss = f"the ghost is {1000 * (info.get('error_m') or 0):.0f} mm off the target"
    return f"{where}: IK not solved, {miss}" if not info.get("ik_ok") else f"{where}: {miss}"


def _short(why, cam):
    """A camera's depth or pose problem, short: "depth STALE", or the reason without its camera name."""
    why = str(why)
    return "depth STALE" if why.startswith("STALE") else why[len(cam) + 2:] if why.startswith(cam + ": ") else why


def _planned_arms(obs, end, model):
    """The obs arms where the queue's planned ``end`` leaves them: its pose and gripper, the joints solved for that pose
    from the measured ones (the IK seed of a ghost placed after the queue)."""
    arms = {s: dict(v) for s, v in (obs.get("arms") or {}).items()}
    for s, v in end.items():
        if s not in arms:
            continue
        if v.get("pose") is not None and model is not None and arms[s].get("joints"):
            q, ok = model.solve(arms[s]["joints"], v["pose"], iterations=200)
            if ok:
                arms[s]["joints"] = q
        arms[s]["pose"] = v.get("pose", arms[s].get("pose"))
        arms[s]["gripper"] = v.get("gripper", arms[s].get("gripper"))
    return arms


def preview_grasp_tool(arm, pose=None, opening=None, cam="cam_head", views=None, radius=0.08, after=None, robot=None):
    from robot import rgbd, viz
    robot, _, session = _session(robot)
    obs = session.observe(wait=5.0, cameras=CAMERAS, depth=True)
    frames = rgbd.frames_from_obs(obs, robot, names=CAMERAS, depth=True, session=session)
    f2d = frames.get(cam)
    action_queue.require_rgbd(f2d, cam, need_depth=False)
    seed = obs                  # the ghost is placed from it (IK seed, pose / gripper not given); images use obs only
    if after == "queue":
        end, _ = action_queue.queue_for(robot).planned_end()
        if end:
            seed = {"arms": _planned_arms(obs, end, f2d.geometry.arm_model)}
    ov = viz.Overlay(cam, frame=f2d, robot=robot, state=obs, geometry=f2d.geometry)
    info = ov.ghost(arm, target=pose, grip=opening, label="", seed=seed, cross=False, legend=False)
    notes = [_ghost_note(info, "target")]      # only what the images cannot show
    if f2d.depth is None:
        why = _short(f2d.depth_error or "missing", cam)
        notes.append(f"2D: {cam} has no depth ({why}): occlusion (red) not checked")
    extra = [(f"{cam}_{arm}_2d", viz.encode_jpeg(ov.render()))]
    depth_frames = {k: fr for k, fr in frames.items() if fr.depth is not None and fr.K is not None and fr.T is not None}
    for c in CAMERAS:                           # cameras left out of the fused 3D view, and why
        fr = frames.get(c)
        if c not in depth_frames:
            why = ("no image" if fr is None else fr.depth_error or "no depth" if fr.depth is None
                   else "no projection matrix" if fr.K is None else fr.pose_error or "no camera pose")
            notes.append(f"3D: {c} skipped ({_short(why, c)})")
    if depth_frames:
        center = pose[:3] if pose is not None else (seed.get("arms") or {}).get(arm, {}).get("pose", [0, 0, 0])[:3]
        v3 = viz.View3D(center=center, center_frame=arm, radius=float(radius), frames=depth_frames,
                        robot=robot, state=obs, geometry=f2d.geometry, size=(480, 360))
        v3.ghost(arm, target=pose, grip=opening, label="", seed=seed, cross=False, legend=False)
        extra.append((f"{cam}_{arm}_3d", viz.encode_jpeg(v3.render(views=views, legend=False))))
    else:
        notes.append("3D: no camera has both depth and a known pose")
    notes = [n for n in notes if n]
    return {"ok": True, **({"notes": notes} if notes else {})}, {}, extra


def finish_session(robot=None):
    robot, state, session = _session(robot)
    reply = session.finish()
    reply = end_result({**reply, **daemon_exit(robot, state)})
    ended = reply.get("ended") or {}
    ok = bool(reply.get("ok"))
    return {"ok": ok, "state": reply.get("state"), "dropped_frames": reply.get("dropped_frames"),
            "reason": ended.get("reason"), "session_end_sent": ended.get("session_end_sent"),
            "session_ended": reply["session_ended"], "daemon_exited": reply.get("daemon_exited"),
            "stop_sent": ended.get("stop_sent"), "note": reply.get("note"), "error": reply.get("error"),
            "error_code": None if ok else "DAEMON_ERROR"}


def emergency_stop(robot=None):
    """Same as ``python3 -m robot stop``: fenced bridge /stop with the session owner, then the daemon ends; without
    a live daemon a plain /stop to the device."""
    robot = _common.pick_robot(robot)
    state = _common.read_state(robot) or {}
    live = _common.daemon_alive(state)
    if RUN_ROBOT and not live:
        raise SkillError(f"{robot} has no live session daemon", "NO_SESSION")
    reply = stop_device(robot, state, _common.attach(robot, state) if live else None)
    reply.pop("bridge_url", None)
    if not reply["ok"]:
        reply["error_code"] = "DAEMON_ERROR"
    return reply


def queue_tool(robot=None, stop=False, flush=False, replace_from=None, actions=None,
               hook_add=None, hook_remove=None):
    """Status of the robot's action queue; or stop / flush; or queue ``actions`` (after the waiting ones, or in place of
    ``replace_from`` and everything behind it); or add / remove post-motion 3D perception hooks.  stop / flush run
    first, whatever fails after them; with actions / replace_from they are INVALID_ARGS (nothing queued; the error says
    what the stop / flush did)."""
    q = action_queue.queue_for(robot)
    out = {"ok": True}
    if stop:
        out.update(q.stop("stopped by your queue call"))
    elif flush:
        out["flushed"] = q.flush()
    try:
        if (stop or flush) and (actions is not None or replace_from is not None):
            raise SkillError("actions / replace_from cannot come with stop / flush: nothing queued")
        _queue_rest(q, out, replace_from, actions, hook_add, hook_remove)
    except SkillError as error:
        if stop or flush:
            done = {k: out[k] for k in ("stopped", "dropped", "flushed") if k in out}
            raise SkillError(f"{error}; the {'stop' if stop else 'flush'} was done first: {json.dumps(done)}",
                             error.code) from None
        raise
    if "queued" not in out:                           # else queued actions: the motion calls' immediate return
        out.pop("hook_added", None)                   # its queue.hooks lists it
        out["queue"] = q.status()
    return out


def _queue_rest(q, out, replace_from, actions, hook_add, hook_remove):
    """queue_tool after a stop / flush: the hooks, then the actions."""
    if hook_remove is not None:
        out["hooks_removed"] = q.remove_hook(hook_remove)
    if hook_add is not None:
        if (tool := hook_add.get("tool")) and not _allowed(tool):
            raise SkillError(f"unknown hook tool {tool!r}")
        out["hook_added"] = q.set_hook(hook_add)
    if actions is not None or replace_from is not None:
        _sync_tools()
        motion = {name: entry for name, entry in MOTION.items() if _allowed(name)}
        entries = []
        for index, action in enumerate(actions or []):
            name, args = action.get("tool"), dict(action.get("args") or {})
            if name not in motion:
                raise SkillError(f"actions[{index}]: {name!r} is not a motion tool ({', '.join(sorted(motion))})")
            run, plan, schema = motion[name]
            robot = args.pop("robot", None)                        # null = omitted: the queue's robot
            if robot not in (None, q.robot):                       # never run it on another robot than it names
                raise SkillError(f"actions[{index}] ({name}): " + (run_refusal(robot) or (
                    f"robot={robot!r} is not this queue's robot ({q.robot})")))
            if "robot" in schema["properties"]:
                args["robot"] = q.robot
            try:
                jsonschema.validate(args, schema)
            except jsonschema.ValidationError as error:
                raise SkillError(f"actions[{index}] ({name}): {_schema_error(error)}") from None
            entries.append((name, run, plan, args))
        items, replaced = q.add(entries, replace_from=replace_from)
        out.update(q.queued(items, many=True), **({"replaced": replaced} if replaced else {}))


def reachable(arm, poses, robot=None, after=None, free=None):
    robot, _, session = _session(robot)
    planned = action_queue.queue_for(robot).planned_end() if after == "queue" else (None, True)
    return reach.brief(reach.reachable(robot, arm, poses, after, session=session, planned=planned, free=free))


def lookup_tool(query, kind=None, k=5):
    """lookup: the best hits among the run root's skill cards, the tools this server lists and tools/tools.md
    sections, one plain-text line each."""
    tools = {name: (description, _listed(schema)) for name, (description, schema, _) in _visible().items()
             if name != "lookup"}
    try:
        hits = lookup.search(tools_root(), query, kind, k, tools=tools)
    except ValueError as error:
        raise SkillError(str(error), "INVALID_ARGS") from None
    if not hits:
        return f"no {kind or 'skill, tool or manual'} hit for {query!r}"
    return "\n".join(f"{h['kind']} {h['name']} — {h['summary']} — {h['where']}" for h in hits)


def _schema(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


HSV_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "description": "OpenCV HSV range (H 0..179, S 0..255, V 0..255); h[0] > h[1] wraps around red",
    "properties": {k: {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}
                   for k in ("h", "s", "v")},
}
POSE7_SCHEMA = {"type": "array", "minItems": 7, "maxItems": 7, "items": {"type": "number"},
                "description": "TCP pose [x, y, z, qw, qx, qy, qz] in the arm's base frame"}
CAM_SCHEMA = {"type": "string", "enum": list(CAMERAS), "default": "cam_head"}
HOOK_SCHEMA = _schema({
    "name": {"type": "string", "minLength": 1, "maxLength": 40,
             "description": "unique hook name (1..40 chars)"},
    "kind": {"type": "string", "enum": list(action_queue.HOOK_KINDS),
             "description": "hsv_3d (colored object 3D quantiles) or tool (custom non-motion perception skill in "
                            "tools/; default when tool is given)"},
    "tool": {"type": "string", "minLength": 1,
             "description": "for kind=tool: name of a non-motion perception skill in tools/"},
    "args": {"type": "object",
             "description": "for kind=tool: arguments passed to the perception skill's run()"},
    "return_image": {"type": "boolean", "default": False,
                     "description": "for kind=tool: attach up to 1 rendered image (e.g. 3D point-cloud slice) "
                                    "returned by the perception skill"},
    "cam": CAM_SCHEMA,
    "hsv_range": HSV_SCHEMA,
}, ("name",))

FIXED = {
    "listen": ("Measure microphone levels, peak times and dominant frequencies. Returns a waveform and spectrogram. "
               "A background request returns a clip_id for a separate read.",
               _schema({"robot": ROBOT,
                        "duration_s": {"type": "number", "minimum": audio.MIN_SECONDS, "maximum": audio.MAX_SECONDS},
                        "background": {"type": "boolean", "default": False},
                        "clip_id": {"type": "string", "minLength": 1},
                        **({} if RUN_ROBOT else {"return_audio": {"type": "boolean", "default": False,
                            "description": "Also return a native MCP audio/wav block for audio-capable clients."}})}),
               lambda a: listen(**a)),
    "status": ("Status of the robot's session: the current (or last) action, the measured TCP pose and gripper per "
               "arm, the end reason once it ended, and the device phase when it is not ready.",
               _schema({"robot": ROBOT}), lambda a: (status(**a), {})),
    "observe": (("Current camera JPEGs (640x480) of the robot: images only, no state JSON (an error still returns its "
                 "JSON); cams selects a subset. "
                 if ONLY else
                 "Current snapshot of the robot: per-arm measured TCP pose, gripper and joints, plus the 640x480 camera "
                 "JPEGs (cam_head, cam_left_wrist, cam_right_wrist; cams selects a subset); stale says when the "
                 f"images or the state are over {STALE_S:g} s old. ")
                + "Zoom: roi=[x0, y0, x1, y1] in the 640x480 pixels of the one camera in cams (exactly one) returns "
                  "only that region, magnified scale times (long side capped at 1280 px), cut from the device's "
                  "full-resolution frame when it has one, else the 640x480 image upscaled"
                + ("." if ONLY else "; its JSON: to_image: crop pixel (u, v) -> x = x0 + u / scale, y = y0 + v / "
                   "scale, the pixels measure_3d / preview_grasp take; a note when it was upscaled or scale lowered."),
                _schema({"robot": ROBOT,
                         "cams": {"type": "array", "uniqueItems": True, "items": {"enum": list(CAMERAS)},
                                  "description": "cameras to return (default all three; [] for none; exactly one "
                                                 "with roi)"},
                         "roi": {"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "number"},
                                 "description": "zoom box [x0, y0, x1, y1] in the camera's 640x480 image pixels"},
                         "scale": {"type": "integer", "minimum": 1, "maximum": 8, "default": 2,
                                   "description": "roi magnification"}}),
                lambda a: observe(**a)),
    "observe_depth": ("Show the current depth frame. Near pixels are bright and missing readings are magenta. "
                      "near_m and far_m describe the preview range in metres.",
                      _schema({"robot": ROBOT,
                               "cam": CAM_SCHEMA}),
                      lambda a: observe_depth(**a)),
    "geometry": ("Return the transform between arm bases, TCP-frame gripper dimensions and the measured table "
                 "plane in each base frame. Height in metres is z_m + slope[0] * x + slope[1] * y. "
                 "table_error indicates unavailable depth or camera geometry.",
                 _schema({"robot": ROBOT}), lambda a: geometry(**a)),
    "measure_3d": ("3D positions from a fresh RGB-D frame, in both arm base frames (keys left, right). "
                   "pixels [[u, v], ...]: per frame a list of [x, y, z] in the order given (median depth of a 5x5 "
                   "patch; null where it has none). box [u0, v0, u1, v1]: all the depth points in it (the table "
                   "too, where it shows). hsv_range: its connected components over the whole image (not limited to "
                   f"box; box and hsv_range are independent) of at least {MIN_COMPONENT_PX} pixels, the largest "
                   f"{MAX_COMPONENTS} first, each with bbox_uv. A box / component gives n (3D points) and per frame "
                   "center (per-axis median) and lo / hi (5% / 95% per axis: the visible surface's spread, not the "
                   "object's size). Pixels or a box outside the image are INVALID_ARGS.",
                   _schema({"robot": ROBOT, "cam": CAM_SCHEMA,
                            "pixels": {"type": "array", "minItems": 1, "maxItems": 50,
                                       "items": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}},
                            "box": {"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "number"}},
                            "hsv_range": HSV_SCHEMA,
                            "return_image": {"type": "boolean", "default": False}}),
                   lambda a: measure_3d_tool(**a)),
    "preview_grasp": ("Render a candidate TCP pose on a camera image and in fused 3D views when aligned depth "
                      "is available. The default pose is the current pose. Red marks depth in front of the rendered "
                      "arm. Pink marks points between the jaws. Notes identify missing data or IK errors.",
                      _schema({"robot": ROBOT, "arm": _common.MOVE_PARAMS["arm"],
                               "pose": POSE7_SCHEMA,
                               "opening": {"type": "number", "minimum": 0, "maximum": 1,
                                           "description": "ghost gripper opening 0..1 (default current)"},
                               "cam": CAM_SCHEMA,
                               "views": {"type": "array", "minItems": 1, "maxItems": 4,
                                         "items": {"type": "string", "enum": list(PREVIEW_VIEWS)}},
                               "radius": {"type": "number", "minimum": 0.04, "maximum": 0.5, "default": 0.08},
                               "after": {"enum": ["queue"], "description": "seed IK from the action queue's planned_end"}},
                              ("arm",)),
                      lambda a: preview_grasp_tool(**a)),
    "finish_session": ("End the robot's session normally (/session end + /stop; the arms hold position). Afterwards "
                       "no tool can move the robot until a human starts a new session.",
                       _schema({"robot": ROBOT}), lambda a: (finish_session(**a), {})),
    "emergency_stop": ("Request an emergency stop and end the session. "
                       + ("queue with stop=true cancels motion inside the session." if not ONLY or "queue" in ONLY else ""),
                       _schema({"robot": ROBOT}), lambda a: (emergency_stop(**a), {})),
    "queue": ("The robot's action queue of motion tools. No arguments: status (running id and name; waiting; "
              "planned_end = where the queued actions leave each arm, planned_end_exact false when one could not be "
              "planned; hooks = active post-motion 3D checks, when any). stop: halt "
              "the arms where they are and drop everything queued. flush: drop the waiting ones (the running one goes "
              "on). stop / flush run first and cannot come with actions / replace_from (queue those in a new call). "
              "actions [{tool, args}]: queue these after the waiting ones (-> their ids, the queue line and "
              "planned_end of the arms they move); with replace_from=<id>: drop that "
              "waiting action and everything behind it first (to replace a plan that no longer fits). hook_add: attach "
              "or update a post-motion 3D perception hook (built-in zero-image hsv_3d: the 2 largest hsv_range "
              f"components of cam of at least {action_queue.HSV_HOOK_MIN_PX} pixels, no table filter, reported like "
              "measure_3d's; or a custom "
              "kind=tool perception skill in tools/ with optional return_image=true for 1 rendered image) appended to "
              "every queue report; hook_remove: remove one hook by name or "
              "'*' / 'all' to clear all hooks (processed before "
              f"hook_add). At most {action_queue.MAX_WAITING} actions wait and {action_queue.MAX_HOOKS} hooks run.",
              _schema({"robot": ROBOT, "stop": {"type": "boolean"}, "flush": {"type": "boolean"},
                       "replace_from": {"type": "integer", "description": "id of a waiting action"},
                       "actions": {"type": "array", "maxItems": action_queue.MAX_WAITING, "items": {
                           "type": "object", "required": ["tool"], "additionalProperties": False,
                           "properties": {"tool": {"type": "string", "description": "a motion tool's name"},
                                          "args": {"type": "object", "description": "its arguments"}}}},
                       "hook_add": {**HOOK_SCHEMA,
                                    "description": "attach/update a post-motion 3D perception hook"},
                       "hook_remove": {"type": "string", "minLength": 1,
                                       "description": "remove a post-motion hook by name, or '*' / 'all' to clear"}}),
              lambda a: (queue_tool(**a), {})),
    "reachable": ("Check candidate TCP paths without moving. Returns a summary, per-pose reachability and "
                  "available clearance and joint-limit margins or a rejection code and reason. "
                  "The start defaults to the commanded pose. after accepts queue or explicit arm poses or joints. "
                  "Optional orientation search reports the chosen pose and angular deviation.",
                  _schema({"robot": ROBOT, "arm": _common.MOVE_PARAMS["arm"],
                           "poses": {"type": "array", "minItems": 1, "maxItems": reach.MAX_POSES, "items": {
                               "type": "array", "minItems": 7, "maxItems": 7, "items": {"type": "number"}},
                               "description": "candidate TCP poses [x, y, z, qw, qx, qy, qz] in the arm's base frame"},
                           "after": {"anyOf": [{"enum": ["queue"]}, {"type": "object"}],
                                     "description": "start of the moves (default: the commanded pose)"},
                           "free": {"type": "string", "enum": ["none", "yaw", "yaw180", "orientation"],
                                    "default": "none",
                                    "description": "optional orientation search around each target pose's xyz: yaw "
                                                   "(12 angles around approach), yaw180 (0/180 jaw symmetry), or "
                                                   "orientation (tilted + yaw candidates)"}},
                          ("arm", "poses")),
                  lambda a: (reachable(**a), {})),
    "lookup": ("Search the skill cards (skills/s1_skills/<name>.md), this server's tools and the tools manual "
               "(tools/tools.md, by section) by keywords (BM25 over names, descriptions and full text); does not touch "
               "the robot. Plain text, one hit per line, best first: <kind> <name> — <when it applies, or its first "
               "sentence> — <where: the card file or manual lines to Read; a tool's parameters, ? = optional>.",
               _schema({"query": {"type": "string", "minLength": 1,
                                  "description": "keywords: a situation, an action, a parameter name, ..."},
                        "kind": {"type": "string", "enum": list(lookup.KINDS),
                                 "description": "only this kind of document (default all)"},
                        "k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5,
                              "description": "at most this many hits"}},
                       ("query",)),
               lambda a: (lookup_tool(**a), {})),
}


# -- skill tools -------------------------------------------------------------------------------------------------
def _inject_perception_context(accepted, args):
    """Inject the requested perception fields from one snapshot."""
    explicit = {k: p for k, p in accepted.items()
                if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)}
    wanted = [k for k in CONTEXT if k in explicit and k not in args]
    if not wanted:
        return args
    required_ctx = any(explicit[k].default is inspect.Parameter.empty for k in wanted)
    try:
        robot, _, session = _session(args.get("robot"))
    except SkillError:
        if required_ctx:
            raise
        return args

    need_obs = any(k in wanted for k in ("frames", "obs", "arms"))
    obs = session.observe(wait=5.0, depth="frames" in wanted) if need_obs else {}
    out = dict(args)
    if "frames" in wanted or "geometry" in wanted:
        frames = action_queue.HookFrames(robot, obs, session)
        if "frames" in wanted:
            out["frames"] = frames
        if "geometry" in wanted:
            out["geometry"] = frames.geometry
    if "obs" in wanted:
        out["obs"] = obs
    if "arms" in wanted:
        out["arms"] = action_queue.observed_arms(obs, session.status(monitor=True).get("measured") or {})
    return out


def skill_tool(module, motion=None):
    """(description, inputSchema, handler) of a registered skill module. A motion
    tool (SPEC ``moves_robot``) is queued (registered in MOTION for the queue tool): the call returns at once, the
    worker runs it with wait=True; its dry run (``plan``) only plans the queue's planned_end."""
    spec, accepted = module.SPEC, inspect.signature(module.run).parameters
    moves = bool(spec.get("moves_robot"))
    schema = tool_schema(module)

    def run(args):
        call_args = args if moves else _inject_perception_context(accepted, args)
        return module.run(**call_args, **({"wait": True} if "wait" in accepted else {}))

    plan = (lambda args: module.run(**{**args, "dry_run": True})) if "dry_run" in accepted else None

    def handler(args):
        return_images = args.pop("return_image", False)   # run()'s keyword stays return_images
        if moves:
            return action_queue.queue_for(args.get("robot")).submit(spec["name"], run, plan, args), {}
        if "return_images" in accepted:
            args = {**args, "return_images": bool(return_images)}
        result = run(args)
        images = {}
        if isinstance(result, dict) and return_images:
            raw_imgs = result.get("images")
            if isinstance(raw_imgs, dict) and raw_imgs:
                images = {str(k): v for k, v in raw_imgs.items() if v is not None}
            elif result.get("image") is not None:
                jpeg = action_queue.to_jpeg_bytes(result.get("image"))
                if jpeg is not None:
                    images = {spec["name"]: jpeg}
        if isinstance(result, dict):
            result = _clean_result_dict(result)
        return (result if isinstance(result, dict) else {"ok": True, "result": result, "error": None, "error_code": None}), images

    if moves:
        (MOTION if motion is None else motion)[spec["name"]] = (run, plan, schema)
    description = spec["description"] + (QUEUED_NOTE if moves else "")
    return description, schema, handler


def _sync_tools():
    """Refresh dynamically discovered ``$COHERE_TOOLS_ROOT/tools`` skills (never shadowing ``FIXED``).  MOTION is rebuilt
    aside and swapped in by one assignment: a concurrent call never sees it empty."""
    global MOTION
    with REGISTRY_LOCK:
        motion = {}
        tools = {name: skill_tool(module, motion) for name, module in discover_skills().items() if name not in FIXED}
        tools.update(FIXED)
        MOTION = motion
        return tools


def _clean_result_dict(result: dict) -> dict:
    """Strip raw binary / ndarray image payloads from the JSON text summary (attached separately as ImageContent)."""
    out = {}
    for k, v in result.items():
        if k == "image" and not isinstance(v, (str, int, float, bool, type(None))):
            continue
        if k == "images" and isinstance(v, dict):
            kept = {ik: iv for ik, iv in v.items() if isinstance(iv, str)}
            if kept:
                out[k] = kept
            continue
        if k == "images" and isinstance(v, (list, tuple)):
            kept = [iv for iv in v if isinstance(iv, str)]
            if kept:
                out[k] = kept
            continue
        if isinstance(v, (bytes, bytearray)) or hasattr(v, "shape"):
            continue
        out[k] = v
    return out
def _failure(error, code):
    return {"ok": False, "error": error, "error_code": code}


def _call(handler, args):
    """Run a tool handler (in a worker thread) -> (result dict or None, {camera: jpeg path}, [(label, jpeg bytes)]);
    never raises."""
    try:
        out = handler(args)
        if len(out) == 2:
            return out[0], out[1], []
        return out
    except SkillError as error:
        return _failure(str(error), error.code), {}, []
    except RobotError as error:
        return _failure(_common.robot_error_message(error), _common.robot_error_code(error)), {}, []
    except Exception as error:
        return _failure(f"internal error: {type(error).__name__}: {error}", "DAEMON_ERROR"), {}, []


def _agent_view(value, top=True):
    """``value`` as the agent reads it: every dict without its None values (lists keep their elements, a dict in one
    is stripped too), the top one also without TOP_DROP."""
    if isinstance(value, dict):
        return {k: _agent_view(v, False) for k, v in value.items() if v is not None and not (top and k in TOP_DROP)}
    if isinstance(value, (list, tuple)):
        return [_agent_view(v, False) for v in value]
    return value


def _content(result, images, extra=()):
    """The tool result: its JSON (``_agent_view``; none when that is empty, or ``result`` is None: S2's observe; a str
    as is: lookup), the JPEGs (``images`` {label: path or bytes}), then ``extra`` (JPEG pairs or AudioContent); "{}" when
    there is nothing else.  isError: ``result``'s ok is false."""
    shown = result if isinstance(result, str) or result is None else _agent_view(result) or None
    text = shown if isinstance(shown, str) or shown is None else action_queue.agent_json(shown)
    content = [] if text is None else [types.TextContent(type="text", text=text)]
    for label, source in images.items():
        if isinstance(source, (bytes, bytearray)) and bytes(source).startswith(b"\xff\xd8"):
            data = bytes(source)
        elif isinstance(source, (str, Path)) and str(source).lower().endswith((".jpg", ".jpeg")):
            try:
                data = Path(source).read_bytes()
            except OSError as error:
                content.append(types.TextContent(type="text", text=f"{label}: image unavailable ({error.strerror})"))
                continue
        else:
            data = action_queue.to_jpeg_bytes(source)
            if data is None:
                content.append(types.TextContent(type="text", text=f"{label}: image unavailable"))
                continue
        content += [types.TextContent(type="text", text=label),
                    types.ImageContent(type="image", data=base64.b64encode(data).decode(), mime_type="image/jpeg")]
    for item in extra:
        if isinstance(item, types.AudioContent):
            content.append(item)
            continue
        label, data = item
        content += [types.TextContent(type="text", text=label),
                    types.ImageContent(type="image", data=base64.b64encode(data).decode(), mime_type="image/jpeg")]
    content = content or [types.TextContent(type="text", text="{}")]      # never an empty reply
    return types.CallToolResult(content=content, is_error=isinstance(result, dict) and not result.get("ok"))


def _schema_error(error):
    """Include the path to a nested argument in validation errors."""
    path = ".".join(str(p) for p in error.absolute_path)
    where = f" ({path})" if path else ""
    return f"invalid arguments{where}: {error.message}"


def _signature(tools):
    """What a client sees of the tools (names, descriptions, input schemas)."""
    return json.dumps({name: [description, _listed(schema)] for name, (description, schema, _) in tools.items()},
                      sort_keys=True, default=str)


def _listed(schema):
    """A tool's input schema as listed: without ``robot`` when this server runs for one robot (RUN_ROBOT)."""
    if not RUN_ROBOT or "robot" not in schema["properties"]:
        return schema
    return {**schema, "properties": {k: v for k, v in schema["properties"].items() if k != "robot"},
            "required": [k for k in schema.get("required", ()) if k != "robot"]}


def _allowed(name):
    return (not ONLY or name in ONLY) and name not in HIDE


def _visible():
    """_sync_tools(), only the COHERE_TOOLS_ONLY ones when it is set, never the COHERE_TOOLS_HIDE ones."""
    return {name: tool for name, tool in _sync_tools().items() if _allowed(name)
            and (name != "listen" or not RUN_ROBOT or audio.supported(RUN_ROBOT))}


def build_server():
    changes = InMemorySubscriptionBus()
    listed = {"tools": _signature(_visible())}        # the tool set the client knows

    async def list_tools(ctx, params):
        tools = await anyio.to_thread.run_sync(_visible)
        listed["tools"] = _signature(tools)
        listing = [types.Tool(name=name, description=description, input_schema=_listed(schema))
                   for name, (description, schema, _) in tools.items()]
        return types.ListToolsResult(tools=listing)

    async def call_tool(ctx, params):
        tools = await anyio.to_thread.run_sync(_visible)
        if (signature := _signature(tools)) != listed["tools"]:   # a skill added / edited / removed in tools/
            listed["tools"] = signature
            await changes.publish(ToolsListChanged())
        if params.name not in tools:
            only = f" (this server runs only {', '.join(sorted(ONLY))})" if ONLY else ""
            return _content(_failure(f"unknown tool {params.name!r}{only}", "INVALID_ARGS"), {})
        _, schema, handler = tools[params.name]
        args = dict(params.arguments or {})
        if RUN_ROBOT and "robot" in schema["properties"]:     # listed without robot: the run's, filled in here
            try:
                args["robot"] = _common.pick_robot(args.get("robot"))
            except SkillError as error:                       # another robot: refused before anything runs
                return _content(_failure(str(error), error.code), {})
        try:
            jsonschema.validate(args, schema)
        except jsonschema.ValidationError as error:
            return _content(_failure(_schema_error(error), "INVALID_ARGS"), {})
        result, images, extra_images = await anyio.to_thread.run_sync(_call, handler, args)
        pending = action_queue.take_pending()            # no orchestrator channel: reports ride on the next result
        texts = [text for text, _, _ in pending if text is not None]
        if texts:
            result = "\n".join([result, *texts]) if isinstance(result, str) else \
                {**(result or {"ok": True}), "queue_reports": texts}
        extra = list(extra_images) + [(label, jpeg) for _, label, jpeg in pending if jpeg]
        return _content(result, images, extra)

    return Server("cohere-tools", version="1", instructions=instructions(_visible()), on_list_tools=list_tools,
                  on_call_tool=call_tool, on_subscriptions_listen=ListenHandler(changes))


def _motion_tool(name):
    """(run, plan, schema) of the motion tool ``name`` this server runs (code's calls: action_queue.serve), else None."""
    return MOTION.get(name) if name in _visible() else None


async def serve():
    server = build_server()
    if RUN_ROBOT and "queue" in _visible():         # S1's in a run: its code's motions go through the queue too
        action_queue.serve(RUN_ROBOT, _motion_tool)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(serve)
