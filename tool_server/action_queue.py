"""Serialize motion calls per robot and publish terminal reports.

One worker runs each queue and one reporter evaluates read-only hooks from
a snapshot taken at completion. A failure cancels pending actions. A stop
aborts the active item and cancels the daemon action. Flush and replacement
only affect pending items. Plans chain dry runs from the commanded poses.
The channel stores the identifier counter and active hooks across restarts.
Python calls in a run use an authenticated local socket to enter this queue.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import errno
import hmac
import inspect
import json
import math
import os
from pathlib import Path
import queue
import re
import socket
import sys
import threading
import time

import jsonschema

from robot.client import CAMERAS, run_refusal
from tool_server.registry import FIXED_TOOLS, discover_skills as discover_skills, load_skill, tools_root as tools_root
from tool_server.schema import tool_schema
from tools import _common
from tools._common import SkillError

MAX_WAITING = 6                       # actions waiting behind the running one
MAX_HOOKS = 8                         # max active post-motion perception hooks per queue
HOOK_KINDS = ("hsv_3d", "tool")
HOOK_FIELDS = {
    "hsv_3d": {"name", "kind", "cam", "hsv_range"},
    "tool": {"name", "kind", "tool", "args", "return_image"},
}
HSV_HOOK_OBJECTS = 2                  # an hsv_3d hook reports the largest this many components (both base frames)
HSV_HOOK_MIN_PX = 16                  # ... of at least this many pixels (measure_3d's: MIN_COMPONENT_PX)
HOOK_TIMEOUT_S = 5.0
HOOK_SLOW_S = 1.0
HOOK_MAX_CHARS = 400
HOOK_META_KEYS = frozenset({
    "ok", "skill", "version", "robot", "images", "image", "obs_seq", "duration_s", "error", "error_code",
})
HSV_BOUNDS = {"h": (0.0, 179.0), "s": (0.0, 255.0), "v": (0.0, 255.0)}
SETTLE_WAIT_S = 30.0                  # after an item: wait this long at most for the daemon's last action to end
STRIP = ("cam_head", "cam_left_wrist", "cam_right_wrist")   # a report's camera strip, left to right
POLL_S = 0.2
CHANNEL_ENV = "COHERE_QUEUE_DIR"
SAVED = "queue.json"                  # <channel>/: the hooks and the id counter, for the next tool_server (_load)
# a custom tool's result in its report's outcome line: without these, at most OUTCOME_CHARS of its rounded JSON
OUTCOME_DROP = ("ok", "error", "error_code", "images", "image", "version", "skill", "robot", "dry_run", "duration_s",
                "obs_seq", "frame", "input", "reference", "action")
OUTCOME_CHARS = 600
RESET = "reset"                       # the tool that leaves both arms at the zero pose (zero_end)
GRIPPER = "gripper"                   # its report names only that arm's gripper when it succeeded mid-chain


def _is_num(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _is_int(value):
    return not isinstance(value, bool) and isinstance(value, int)


def _validate_hsv_range(raw):
    if not isinstance(raw, dict) or not raw:
        raise SkillError("hsv_range must be a non-empty object with h/s/v ranges", "INVALID_ARGS")
    extra = set(raw) - set(HSV_BOUNDS)
    if extra:
        raise SkillError(f"hsv_range has unknown key(s): {', '.join(sorted(extra))}", "INVALID_ARGS")
    out = {}
    for key, pair in raw.items():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(_is_num(v) for v in pair):
            raise SkillError(f"hsv_range.{key} must be [lo, hi] numbers", "INVALID_ARGS")
        lo, hi = float(pair[0]), float(pair[1])
        b_lo, b_hi = HSV_BOUNDS[key]
        if not (b_lo <= lo <= b_hi and b_lo <= hi <= b_hi):
            raise SkillError(f"hsv_range.{key} values must be within {b_lo:g}..{b_hi:g}", "INVALID_ARGS")
        if key != "h" and lo > hi:
            raise SkillError(f"hsv_range.{key} requires lo <= hi (got [{lo}, {hi}])", "INVALID_ARGS")
        out[key] = [lo, hi]
    return out


def _validate_tool_hook(name: str, spec: dict, robot: str | None = None) -> dict:
    tool_name = spec.get("tool")
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise SkillError(f"hook {name!r} (tool): 'tool' must be a non-empty skill name in tools/", "INVALID_ARGS")
    if tool_name in FIXED_TOOLS:
        raise SkillError(f"hook {name!r}: {tool_name!r} is a fixed server tool, not a perception skill in tools/",
                         "INVALID_ARGS")
    try:
        module = load_skill(tool_name, strict=True)
    except SkillError as exc:
        raise SkillError(f"hook {name!r}: {exc}", "INVALID_ARGS") from None
    if bool(module.SPEC.get("moves_robot")):
        raise SkillError(
            f"hook {name!r}: tool {tool_name!r} has moves_robot=True; only non-motion perception tools can be used "
            "as hooks",
            "INVALID_ARGS",
        )
    raw_ret_img = spec.get("return_image")
    if raw_ret_img is not None and not isinstance(raw_ret_img, bool):
        raise SkillError(f"hook {name!r}: return_image must be a boolean", "INVALID_ARGS")
    raw_args = spec.get("args")
    if raw_args is None:
        raw_args = {}
    if not isinstance(raw_args, dict):
        raise SkillError(f"hook {name!r}: args must be an object", "INVALID_ARGS")
    normalized_args = copy.deepcopy(raw_args)
    if robot is not None and normalized_args.get("robot", robot) != robot:
        raise SkillError(f"hook {name!r} must use the queue's robot")

    schema = tool_schema(module, hook=True)
    if robot is not None and "robot" in schema["properties"]:
        normalized_args["robot"] = robot
    try:
        jsonschema.validate(normalized_args, schema)
    except jsonschema.SchemaError as error:
        raise SkillError(f"hook {name!r} ({tool_name}): bad tool schema: {error.message}", "INVALID_ARGS") from None
    except jsonschema.ValidationError as error:
        path = ".".join(str(p) for p in error.absolute_path)
        where = f" ({path})" if path else ""
        raise SkillError(f"hook {name!r} ({tool_name}) invalid args{where}: {error.message}", "INVALID_ARGS") from None
    out = {"name": name, "kind": "tool", "tool": tool_name, "args": normalized_args}
    if raw_ret_img is True:
        out["return_image"] = True
    return out


def _validate_hook_spec(spec, robot=None):
    if not isinstance(spec, dict):
        raise SkillError("hook_add must be an object", "INVALID_ARGS")
    name = spec.get("name")
    if not isinstance(name, str) or not 1 <= len(name) <= 40 or not name.strip() or name in ("*", "all"):
        raise SkillError("hook name must be a non-empty string (1..40 chars, not '*' or 'all')", "INVALID_ARGS")
    kind = spec.get("kind")
    if kind is None and spec.get("tool") is not None:
        kind = "tool"
    if kind not in HOOK_KINDS:
        raise SkillError(f"hook {name!r}: kind must be one of {', '.join(HOOK_KINDS)}", "INVALID_ARGS")
    extra = set(spec) - HOOK_FIELDS[kind]
    if extra:
        raise SkillError(f"hook {name!r} ({kind}): unsupported field(s) {', '.join(sorted(extra))}", "INVALID_ARGS")
    if kind == "tool":
        return _validate_tool_hook(name, spec, robot=robot)
    cam = "cam_head" if spec.get("cam") is None else spec["cam"]
    if cam not in CAMERAS:
        raise SkillError(f"hook {name!r}: cam must be one of {', '.join(CAMERAS)}", "INVALID_ARGS")
    if spec.get("hsv_range") is None:                                            # hsv_3d
        raise SkillError(f"hook {name!r} (hsv_3d): hsv_range is required", "INVALID_ARGS")
    return {"name": name, "kind": "hsv_3d", "cam": cam, "hsv_range": _validate_hsv_range(spec["hsv_range"])}


def _grip_state(status, side):
    """Show the commanded opening alongside the measurement without inferring object state."""
    command = ((status.get("commanded") or {}).get(side) or {}).get("gripper")
    measured = ((status.get("measured") or {}).get(side) or {}).get("gripper")
    if not (status.get("gripper_commanded") or {}).get(side) or command is None or measured is None:
        return ""
    return f" (commanded {round(command, 3):g})" if round(command, 3) != round(measured, 3) else ""


def _fmt_xyz(xyz):
    return f"[{float(xyz[0]):.3f}, {float(xyz[1]):.3f}, {float(xyz[2]):.3f}]"


def require_rgbd(frame, cam, need_depth=True):
    """Require projection data and, for metric measurements, synchronized depth."""
    if frame is None:
        raise SkillError(f"camera {cam!r} returned no frame", "NO_DEPTH")
    if need_depth and frame.depth is None:
        why = frame.depth_error or f"camera {cam!r} has no depth frame"
        raise SkillError(why, "STALE" if why.startswith("STALE") else "NO_DEPTH")
    if frame.K is None:
        raise SkillError(f"camera {cam!r} has no projection matrix", "GEOMETRY_UNAVAILABLE")
    if frame.T is None:
        raise SkillError(frame.pose_error or f"camera {cam!r} has no pose", "GEOMETRY_UNAVAILABLE")


def observed_arms(obs, measured):
    """Prefer the snapshot's arm values and fill missing fields from the status."""
    arms = {}
    for side in _common.SIDES:
        snapshot = (obs.get("arms") or {}).get(side) or {}
        values = {**(measured.get(side) or {}), **{k: v for k, v in snapshot.items() if v is not None}}
        if values:
            arms[side] = values
    return arms


def _json_default(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


# What an agent reads -- MCP tool results (mcp_server._content) and the queue report text (_report, hook lines) -- has
# every float rounded to AGENT_DECIMALS: 0.1 mm in metres, ~0.006 deg as radians or quaternion components.  Ints stay
# ints; a value already rounded tighter keeps its digits.  Internal data, logs, the report JSON's other fields and the
# daemon API keep full precision.
AGENT_DECIMALS = 4


def agent_value(value):
    """``value`` with its floats (also inside dicts, lists, numpy arrays) rounded to AGENT_DECIMALS."""
    if isinstance(value, float):
        return round(value, AGENT_DECIMALS) + 0.0           # + 0.0: no "-0.0"
    if isinstance(value, dict):
        return {k: agent_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [agent_value(v) for v in value]
    if hasattr(value, "tolist"):
        return agent_value(value.tolist())
    return value


def agent_json(value):
    """The JSON text an agent reads (AGENT_DECIMALS)."""
    return json.dumps(agent_value(value), ensure_ascii=False, default=_json_default)


def to_jpeg_bytes(source, quality: int = 88) -> bytes | None:
    """Convert a rendered image (JPEG/PNG bytes, file path, or numpy image/depth array) to valid JPEG bytes."""
    if source is None:
        return None
    try:
        if hasattr(source, "shape") and hasattr(source, "dtype"):
            from robot import viz
            return viz.encode_jpeg(source, quality=quality)
        import io
        from PIL import Image

        if isinstance(source, (bytes, bytearray)):
            raw = bytes(source)
            if raw.startswith(b"\xff\xd8"):
                return raw
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert("RGB")
        else:
            p = Path(source)
            if not p.is_file():
                return None
            raw = p.read_bytes()
            if p.suffix.lower() in (".jpg", ".jpeg") and raw.startswith(b"\xff\xd8"):
                return raw
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, "JPEG", quality=quality)
        return buf.getvalue()
    except Exception:                               # noqa: BLE001
        return None


def extract_skill_jpeg(result) -> bytes | None:
    """Extract at most 1 rendered JPEG from a custom perception skill's return dict (``image`` or first ``images``)."""
    if not isinstance(result, dict) or result.get("ok") is False:
        return None
    cand = result.get("image")
    if cand is None:
        imgs = result.get("images")
        if isinstance(imgs, dict):
            cand = next((v for v in imgs.values() if v is not None), None)
        elif isinstance(imgs, (list, tuple)):
            cand = next((v for v in imgs if v is not None), None)
    return to_jpeg_bytes(cand)


def _takes_frames(tool_name) -> bool:
    """A tool hook's skill reads RGB-D ``frames`` (its post-motion snapshot then carries depth)."""
    module = load_skill(tool_name)
    return module is not None and "frames" in inspect.signature(module.run).parameters


def _format_tool_hook_output(name: str, result, dt: float, has_image: bool = False) -> str:
    if isinstance(result, dict):
        if result.get("ok") is False:
            body = f"FAILED {result.get('error_code') or 'ERROR'}: {result.get('error')}"
        else:
            remaining = {k: v for k, v in result.items() if k not in HOOK_META_KEYS}
            if "summary" in remaining and isinstance(remaining["summary"], str):
                s = remaining.pop("summary").strip()
                if not remaining:
                    body = s or "ok"
                elif s:
                    body = f"{s} {agent_json(remaining)}"
                else:
                    body = agent_json(remaining)
            elif remaining:
                body = agent_json(remaining)
            else:
                body = "ok"
    else:
        body = ("ok" if result is None else str(result).strip()) or "ok"
    body = " ".join(body.split())
    if len(body) > HOOK_MAX_CHARS:
        body = body[:HOOK_MAX_CHARS - 3] + "..."
    if has_image:
        body = f"{body} [1 image]"
    if dt >= HOOK_SLOW_S:
        body = f"{body} (slow: {dt:.1f}s)"
    return f"[after_motion {name}] {body}"


class HookFrames(Mapping):
    """Lazy per-camera RGB-D ``Frame`` cache shared across all post-motion hooks of one motion report."""

    def __init__(self, robot: str, obs: dict, session):
        self._robot = robot
        self._obs = obs
        self._session = _common._ReadOnlySession(session)
        self._geometry = None
        self._cache: dict[str, object] = {}
        self._lock = threading.RLock()

    @property
    def geometry(self):
        with self._lock:
            if self._geometry is None:
                from robot.geometry import for_robot
                self._geometry = for_robot(self._robot)
            return self._geometry

    def _load(self, cam: str):
        with self._lock:
            if cam not in self._cache:
                from robot import rgbd

                built = rgbd.frames_from_obs(self._obs, self._robot, names=(cam,), depth=True,
                                             session=self._session, geometry=self.geometry)
                self._cache[cam] = built.get(cam)
            return self._cache[cam]

    def __getitem__(self, cam: str):
        if cam not in CAMERAS:
            raise KeyError(cam)
        frame = self._load(cam)
        if frame is None:
            raise KeyError(cam)
        return frame

    def get(self, cam: str, default=None):
        if cam not in CAMERAS:
            return default
        frame = self._load(cam)
        return default if frame is None else frame

    def __contains__(self, cam: object) -> bool:
        return isinstance(cam, str) and cam in CAMERAS and self._load(cam) is not None

    def __iter__(self):
        for cam in CAMERAS:
            if self._load(cam) is not None:
                yield cam

    def __len__(self) -> int:
        return sum(1 for _ in self)


class Item:
    def __init__(self, id, name, run, args):
        self.id, self.name, self.run, self.args = id, name, run, args
        self.end, self.exact = None, False            # planned {arm: {"pose", "gripper"}} after it
        self.arms = _common.SIDES                     # the arms it moves (moved_arms)
        self.moves = 0                                # move_tcp calls of its dry run
        self.include_image = True                     # False on intermediate pipelined steps that succeeded
        self.snapshot = None                          # the post-motion hooks' observation as it ended (_snapshot)
        self.stopped = None                           # (why, [dropped labels]) of the stop(s) while it ran
        self.t0 = self.t1 = self.result = None

    @property
    def label(self):
        return f"#{self.id} {self.name}"

    def drop(self, why):
        self.result = {"ok": False, "error": f"not run: {why}", "error_code": "CANCELLED"}


def camera_strip(paths):
    """The cameras' JPEGs (``{camera: path}``) side by side at their original resolution (1920 x 480 for three
    640 x 480: head, left wrist, right wrist), each named -> JPEG bytes, or None (no picture, or no Pillow)."""
    try:
        from PIL import Image, ImageDraw
        import io

        tiles = []
        for cam in STRIP:
            if paths.get(cam):
                with Image.open(paths[cam]) as im:
                    tiles.append((cam, im.convert("RGB")))
        if not tiles:
            return None
        strip = Image.new("RGB", (sum(t.width for _, t in tiles), max(t.height for _, t in tiles)))
        draw, x = ImageDraw.Draw(strip), 0
        for cam, tile in tiles:
            strip.paste(tile, (x, 0))
            draw.text((x + 6, 4), cam, fill=(255, 255, 0))
            x += tile.width
        out = io.BytesIO()
        strip.save(out, "JPEG", quality=90)
        return out.getvalue()
    except Exception:                               # noqa: BLE001 -- the report goes out without the picture
        return None


def outcome(name, result):
    """The end report's ``outcome:`` line, or None when it would only say ok.  A pose move (a move_tcp result: target
    and measured_after poses): "slowed X -> Y s (reason)" when stretched, the joint-space path when taken, and when it
    failed where it stopped (``achieved.target_error_mm``); touch: the contact; gripper /
    reset: nothing; any other tool: its rounded JSON without images and internals (OUTCOME_DROP, OUTCOME_CHARS)."""
    r = result
    action = r.get("action") if isinstance(r.get("action"), dict) else {}
    target, after = r.get("target"), r.get("measured_after")
    pose = isinstance(target, list) and len(target) == 7 and isinstance(after, list) and len(after) == 7
    if "contact" in r and pose and r.get("ok"):
        start = ((r.get("reference") or {}).get("pose") or after)[:3]
        moved = f"{1000 * math.dist(start, after[:3]):.0f} mm travelled"
        if not r["contact"]:
            return f"no contact: reached its target, {moved}"
        return f"contact at z {after[2]:.3f} m, {moved}"
    if pose:
        mm = (r.get("achieved") or {}).get("target_error_mm")
        mm = 1000 * math.dist(target[:3], after[:3]) if mm is None else mm
        deg = math.degrees(_common.quat_angle(_common.unit(target[3:]), _common.unit(after[3:])))
        parts = [] if r.get("ok") else [f"stopped {mm:.0f} mm / {deg:.1f}° off the target"]
        stretched = action.get("stretched") or []
        if stretched:
            why = re.sub(r"\s[\d.]+\s\S+$", "", stretched[0].get("reason", "").split(":")[0])
            joint = re.search(r"\b(left|right) j\d\b", stretched[0].get("reason", ""))
            asked, used = (sum(e.get(k, 0) for e in stretched) for k in ("requested_s", "used_s"))
            parts.append(f"slowed {asked:.1f} → {used:.1f} s ({why}" + (f", {joint[0]}" if joint else "") + ")")
        if action.get("joint_space"):
            arms = sorted({e.get("arm") for e in action["joint_space"] if e.get("arm")})
            parts.append(f"joint-space path ({', '.join(arms)}: the straight line would flip the IK branch)")
        return "; ".join(parts) or None
    if not r.get("ok"):
        return None
    if name == RESET or "gripper" in (r.get("achieved") or {}):
        return None
    rest = {k: v for k, v in r.items() if k not in OUTCOME_DROP and v is not None}
    text = agent_json(rest) if rest else None
    return text if not text or len(text) <= OUTCOME_CHARS else text[:OUTCOME_CHARS - 3] + "..."


def safe(run, args):
    """A tool run that never raises and always returns a result dict (the MCP server's error mapping).  Any
    BaseException (SystemExit too) is a DAEMON_ERROR result, except a KeyboardInterrupt in the main thread (Ctrl-C)."""
    try:
        result = run(dict(args))
    except SkillError as error:
        return {"ok": False, "error": str(error), "error_code": error.code}
    except BaseException as error:                  # noqa: BLE001 -- the queue's worker must survive any tool
        if isinstance(error, KeyboardInterrupt) and threading.current_thread() is threading.main_thread():
            raise
        if isinstance(error, _common.RobotError):
            return {"ok": False, "error": _common.robot_error_message(error),
                    "error_code": _common.robot_error_code(error)}
        return {"ok": False, "error": f"{type(error).__name__}: {error}", "error_code": "DAEMON_ERROR"}
    if not isinstance(result, dict):
        return {"ok": False, "error": f"the tool returned {type(result).__name__}, not a result dict",
                "error_code": "DAEMON_ERROR"}
    return result


def moved_arms(name, args, start, end):
    """The arms an action moves: its ``arm``; else (not a reset: both) those its plan from ``start`` to ``end`` moves, or
    both when it moves none (not planned)."""
    if args.get("arm") in _common.SIDES:
        return (args["arm"],)
    moved = () if name == RESET else tuple(s for s in _common.SIDES if (start or {}).get(s) != (end or {}).get(s))
    return moved or _common.SIDES


def zero_end(robot):
    """{arm: {"pose", "gripper"}} where ``reset`` leaves the arms: all joints 0 (the TCP from the robot's arm model,
    each arm in its own base frame), grippers open; None without an arm model for the robot."""
    from robot.collision import ArmModel
    from robot.motion import matrix_to_quat

    model = ArmModel.for_robot(robot)
    if model is None:
        return None
    m = model.tcp([0.0] * 6)                          # 3 x 4, row-major
    pose = _common.rounded([m[3], m[7], m[11]] + matrix_to_quat([m[0:3], m[4:7], m[8:11]]))
    return {side: {"pose": list(pose), "gripper": 1.0} for side in _common.SIDES}


class ActionQueue:
    def __init__(self, robot, channel=None):
        self.robot, self.channel = robot, Path(channel) if channel else None
        self.cond = threading.Condition()
        self.plan_lock = threading.Lock()             # one add() plans at a time: the plan chain stays consistent
        self.generation = 0                          # invalidates plans on failure, stop and flush
        self.cancelling = 0                          # outstanding daemon cancellations
        self.waiting, self.running, self.counter, self.unreported = [], None, 0, 0
        self.pending = []                             # (text, label, camera strip JPEG) for the next result (no channel)
        self.hooks: dict[str, dict] = {}              # name -> normalized post-motion 3D perception hook spec
        self.hook_threads: dict[str, threading.Thread] = {}   # name -> its last thread (_bounded; the report thread)
        self.abort = threading.Event()
        self.reports = queue.Queue()
        if self.channel:
            self.channel.mkdir(parents=True, exist_ok=True)
            (self.channel / "stop.request").unlink(missing_ok=True)
            self._load()
            self._state()
        for target in (self._work, self._report_loop) + ((self._watch,) if self.channel else ()):
            threading.Thread(target=target, daemon=True, name=f"queue-{target.__name__}-{robot}").start()

    def session(self):
        return _common.attach(self.robot, _common.read_state(self.robot) or {})

    # -- adding ------------------------------------------------------------------------------------------------
    def _check_plan(self, generation):                 # caller holds the lock
        """A cancellation can invalidate a plan even before it acquires plan_lock."""
        r = self.running
        if generation != self.generation or self.cancelling or (r and r.stopped):
            raise SkillError("queue stopped or changed while planning; nothing queued", "CANCELLED")
        if r is not None and r.result is not None and not r.result.get("ok"):
            raise SkillError(f"{r.label} just failed ({r.result.get('error_code')}): nothing queued", "CANCELLED")

    def add(self, entries, replace_from=None):
        """Queue ``entries`` [(name, run, plan, args)] (run(args) -> result; plan(args) = its dry run or None) after
        the waiting ones, or in place of ``replace_from`` and everything behind it.  -> (items, replaced labels).
        SkillError (nothing changed): over MAX_WAITING, ``replace_from`` not waiting, a dry run's INVALID_ARGS."""
        with self.cond:
            generation = self.generation
            self._check_plan(generation)
        with self.plan_lock:
            with self.cond:
                self._check_plan(generation)
                keep = self._index(replace_from)
                idle = self.running is None and not keep
                if keep + len(entries) - idle > MAX_WAITING:
                    raise SkillError(f"at most {MAX_WAITING} actions wait: {self._labels(self.waiting[:keep])} would "
                                     f"stay and {len(entries)} would join them; nothing changed", "ARM_BUSY")
                before = self.waiting[keep - 1] if keep else self.running
                exact = before.exact if before else True
            try:
                start = self._start(before)
            except Exception:                         # noqa: BLE001 -- no plan; the run reports the real problem
                start, exact = None, False
            items = []
            for name, run, plan, args in entries:
                item = Item(0, name, run, args)
                item.end, item.moves, refused = self._plan(plan, args, start)
                if refused:
                    raise SkillError(f"{name}: {refused.get('error')}; nothing queued", "INVALID_ARGS")
                if name == RESET and (zero := zero_end(self.robot)):   # it moves without move_tcp
                    item.end, item.moves = zero, 1
                item.arms = moved_arms(name, args, start, item.end)
                exact = item.exact = exact and item.moves > 0
                start = item.end
                items.append(item)
            with self.cond:
                self._check_plan(generation)
                keep = self._index(replace_from)       # again: the worker may have started one meanwhile
                replaced = self.waiting[keep:]
                del self.waiting[keep:]
                for item in replaced:
                    item.drop(f"replaced by {items[0].name if items else 'nothing'} (replace_from)")
                for item in items:
                    self.counter += 1
                    item.id = self.counter
                self.waiting += items
                self.cond.notify_all()
                self._save()
                self._state()
            return items, [i.label for i in replaced]

    def _index(self, replace_from):                   # caller holds the lock
        if replace_from is None:
            return len(self.waiting)
        if self.running and self.running.id == replace_from:
            raise SkillError(f"{self.running.label} is already running",
                             "INVALID_ARGS")
        for index, item in enumerate(self.waiting):
            if item.id == replace_from:
                return index
        raise SkillError(f"#{replace_from} is not waiting (waiting: {self._labels(self.waiting) or 'nothing'})",
                         "INVALID_ARGS")

    def _start(self, before):
        """Where an action queued behind ``before`` (an item; None: nothing runs or waits) starts: ``before``'s planned
        end, else the commanded pose."""
        if before is not None and before.end is not None:
            return before.end
        return {s: dict(v) for s, v in (self.session().status().get("commanded") or {}).items()}

    @staticmethod
    def _plan(plan, args, start):
        """-> (planned end after the action, its number of moves (0: not planned), the dry run's INVALID_ARGS result or
        None)."""
        if plan is None or start is None:
            return start, 0, None
        _common.local.plan, _common.local.moves = copy.deepcopy(start), 0
        try:
            result = safe(plan, args)
            end, moved = _common.local.plan, _common.local.moves
        finally:
            _common.local.plan = None
        if result.get("ok"):
            return end, moved, None
        return start, 0, result if result.get("error_code") == "INVALID_ARGS" else None

    def submit(self, name, run, plan, args):
        """A motion tool call: -> the immediate result (id, the queue)."""
        return self.queued(self.add([(name, run, plan, args)])[0])

    # -- running -----------------------------------------------------------------------------------------------
    def _work(self):
        while True:
            with self.cond:
                while not self.waiting:
                    self.cond.wait()
                item = self.running = self.waiting.pop(0)
                item.t0 = time.time()
                self.abort.clear()
                self._state()
            _common.local.abort = self.abort
            _common.local.flow = True
            result = self._wait_over(item, safe(item.run, item.args))
            with self.cond:
                item.result = result                  # add() refuses behind a failure until the queue is cleared
            t1 = time.time()
            snapshot = self._snapshot()               # the hooks' moment: before the next item starts
            with self.cond:
                item.t1, item.result, item.snapshot, self.running = t1, result, snapshot, None
                stopped = self.abort.is_set()
                had_next = bool(self.waiting)
                item.include_image = not (result.get("ok") and not stopped and had_next)
                # A stop already dropped every waiting item.
                dropped = self._drop_waiting(f"{item.label} failed") if not result.get("ok") and not stopped else []
                self.unreported += 1
                self.cond.notify_all()
                self._state()
            self.reports.put((item, [d.label for d in dropped]))

    def _wait_over(self, item, result):
        """After an item, before the next: wait until the daemon's last action is over (a tool follows its own moves to
        their end, so this normally finds it over; it covers a tool that did not).  -> ``result``; NOT_SETTLED when it
        was ok but that action did not settle."""
        final, waited = {}, False                     # final: the daemon action this item left running, once over
        try:
            session = self.session()
            current = session.status(monitor=True).get("current_action") or {}
            deadline = time.monotonic() + SETTLE_WAIT_S
            while current.get("id") and current.get("state") not in _common.TERMINAL:
                waited = True
                if time.monotonic() > deadline:
                    current = {**current, "settled": False,
                               "note": f"action {current['id']} still {current.get('state')} after {SETTLE_WAIT_S:g} s"}
                    break
                current = session.api("GET", f"/action/{current['id']}?wait=0.1", timeout=session.timeout + 1.0,
                                      monitor=True)
            final = current if waited else {}
        except Exception as error:
            if waited and result.get("ok"):
                return {**result, "ok": False, "error_code": "DAEMON_ERROR", "error": str(error)}
            return result
        if result.get("ok") and waited and final.get("state") in ("failed", "cancelled", "interrupted"):
            message, code = _common._failure(final, item.args.get("arm"), final.get("error_code"))
            return {**result, "ok": False, "error_code": code, "error": message}
        own = result.get("action") if isinstance(result.get("action"), dict) else {}
        if own.get("settled") is None:
            own = final                               # not a move_tcp result: the action it left running, if any
        if result.get("ok") and own.get("settled") is False:
            if result.get("contact") is True:
                return result
            return {**result, "ok": False, "error_code": "NOT_SETTLED", "error": (
                f"not settled: residual {agent_json(own.get('residual'))} "
                f"({own.get('note') or 'settle check failed'})")}
        return result

    def _snapshot(self):
        """With post-motion hooks: their observation of the moment the item ended, taken in the worker before the next
        item starts (the report thread computes the hooks from it later).  -> (hooks, obs, measured arms, session,
        error) or None.  A failure is the hooks' "unavailable" line, never the motion's."""
        with self.cond:
            hooks = copy.deepcopy(list(self.hooks.values()))
        if not hooks:
            return None
        session = obs = error = None
        arms = {}
        try:
            depth = any(h["kind"] != "tool" or _takes_frames(h["tool"]) for h in hooks)   # else no depth fetch
            session = self.session()
            obs = session.observe(wait=0, depth=depth)
            arms = session.status(monitor=True).get("measured") or {}
        except Exception as exc:                      # noqa: BLE001
            error = exc
        return hooks, obs, arms, session, error

    def stop(self, why="stopped"):
        """Halt the arms where they are (daemon cancel), the running tool sends nothing more, drop the waiting.  The
        running item keeps the reason and what was dropped for its report (a stop from outside: stop.request)."""
        with self.cond:
            running, dropped = self.running, self._drop_waiting(why)
            self.cancelling += 1
            if running is not None:
                why0, before = running.stopped or (why, [])
                running.stopped = (why0, before + [i.label for i in dropped])
            self.abort.set()
            self._state()
        result = {"stopped": running.label if running else None, "dropped": [i.label for i in dropped]}
        try:
            reply = self.session().cancel()
            if reply.get("ok") is not True:
                raise SkillError(reply.get("error") or "daemon cancellation unconfirmed", "DAEMON_ERROR")
        except Exception as error:
            result.update(ok=False, stopped=None, error=str(error), error_code="DAEMON_ERROR")
        finally:
            with self.cond:
                self.cancelling -= 1
        return result

    def flush(self):
        with self.cond:
            dropped = self._drop_waiting("flushed")
            self._state()
        return [i.label for i in dropped]

    def _drop_waiting(self, why):                     # caller holds the lock
        self.generation += 1
        dropped, self.waiting = self.waiting, []
        for item in dropped:
            item.drop(why)
        self.cond.notify_all()                        # code waiting for one of them (wait_for)
        return dropped

    def wait_for(self, item):
        """-> ``item``'s result once it is over: its run's (the one its report has), or how it was dropped."""
        with self.cond:
            self.cond.wait_for(lambda: item.result is not None and item is not self.running)
            return item.result

    def preview(self, plan, args):
        """A dry run from code: planned from where the queue leaves the arms (``planned_end``; nothing queued: the
        commanded pose) as ``add`` plans an action -> its result (logged as a run's); nothing queued."""
        if plan is None:
            raise SkillError("this tool has no dry run", "INVALID_ARGS")
        with self.cond:
            generation = self.generation
        with self.plan_lock:
            with self.cond:
                self._check_plan(generation)
                last = self.waiting[-1] if self.waiting else self.running
            if (last is None or last.end is None) and not _common.daemon_alive(_common.read_state(self.robot)):
                raise SkillError(f"{self.robot} has no live session daemon", "NO_SESSION")
            _common.local.plan, _common.local.moves = copy.deepcopy(self._start(last)), 0
            try:
                result = safe(plan, args)
            finally:
                _common.local.plan = None
            with self.cond:
                self._check_plan(generation)
        _common.log_run(result)
        return result

    # -- state ---------------------------------------------------------------------------------------------------
    @staticmethod
    def _labels(items):
        return ", ".join(i.label for i in items)

    def planned_end(self):
        """-> ({arm: {"pose", "gripper"}} where the running and waiting actions leave the arms, or None = where they
        are commanded now (nothing queued), exact)."""
        with self.cond:
            last = self.waiting[-1] if self.waiting else self.running
            return (copy.deepcopy(last.end), last.exact) if last and last.end else (None, last is None)

    def set_hook(self, spec: dict) -> dict:
        """Validate and store a named post-motion 3D perception hook (up to MAX_HOOKS)."""
        normalized = _validate_hook_spec(spec, robot=self.robot)
        with self.cond:
            if normalized["name"] not in self.hooks and len(self.hooks) >= MAX_HOOKS:
                raise SkillError(f"at most {MAX_HOOKS} active hooks per queue", "INVALID_ARGS")
            self.hooks[normalized["name"]] = normalized
            self._save()
            return copy.deepcopy(normalized)

    def remove_hook(self, name: str) -> list[str]:
        """Remove one post-motion hook by name, or all hooks when name is '*' or 'all'."""
        if not isinstance(name, str) or not name:
            raise SkillError("hook_remove must be a hook name, '*', or 'all'", "INVALID_ARGS")
        with self.cond:
            if name in ("*", "all"):
                removed = list(self.hooks)
                self.hooks.clear()
            else:
                removed = [name] if self.hooks.pop(name, None) is not None else []
            self._save()
            return removed

    def status(self):
        """The queue tool's status: running and waiting {id, name}, ``planned_end`` (``planned_end_exact`` only when
        false), the hooks when there are any."""
        with self.cond:
            end, exact = self.planned_end()
            running = self.running
            out = {"running": None if running is None else {"id": running.id, "name": running.name},
                   "waiting": [{"id": i.id, "name": i.name} for i in self.waiting], "planned_end": _end(end)}
            if not exact:
                out["planned_end_exact"] = False
            if self.hooks:
                out["hooks"] = copy.deepcopy(list(self.hooks.values()))
            return out

    def summary(self):
        """The queue in one line (a report's [queue] line, a motion call's immediate ``queue``)."""
        with self.cond:
            running, waiting = self.running, list(self.waiting)
        if running is None and not waiting:
            return "empty"
        if running is None:                          # just queued: the worker starts it in a moment
            running, waiting = waiting[0], waiting[1:]
            head = f"starting {running.label}"
        else:
            head = f"running {running.label}"
        return head + "; " + (f"waiting: {self._labels(waiting)}" if waiting else "nothing waits")

    def queued(self, items, many=False):
        """The immediate return of queueing ``items``: ``queued`` (its id; ``many``: their ids), the queue line, where
        the queue leaves the arms they move (``planned_end``; every arm after a replace_from that queued nothing;
        ``planned_end_exact`` only when false)."""
        end, exact = self.planned_end()
        arms = {s for i in items for s in i.arms} or set(_common.SIDES)
        out = {"ok": True, "queued": [i.id for i in items] if many else items[0].id, "queue": self.summary(),
               "planned_end": _end({s: v for s, v in end.items() if s in arms} if end else None)}
        if not exact:
            out["planned_end_exact"] = False
        return out

    def _state(self):                                 # caller holds the lock
        if not self.channel:
            return
        busy = self.running is not None or bool(self.waiting) or self.unreported > 0
        state = {"busy": busy, "running": self.running.label if self.running else None,
                 "waiting": [i.label for i in self.waiting], "pid": os.getpid(), "time": time.time()}
        tmp = self.channel / f".state.{os.getpid()}.tmp"
        try:
            tmp.write_text(json.dumps(state))
            tmp.replace(self.channel / "state.json")
        except OSError as error:                      # the worker / report thread go on
            print(f"tool_server: queue state not written: {error}", file=sys.stderr)

    def _load(self):
        """Restore valid hooks and the monotonic action counter on restart."""
        try:
            saved = json.loads((self.channel / SAVED).read_text())
        except (OSError, ValueError):
            return
        if not isinstance(saved, dict):
            return
        if _is_int(saved.get("counter")):
            self.counter = max(self.counter, saved["counter"])
        if isinstance(saved.get("hooks"), dict):
            for name, spec in saved["hooks"].items():
                if len(self.hooks) >= MAX_HOOKS:
                    break
                try:
                    hook = _validate_hook_spec(spec, self.robot)
                except SkillError:
                    continue
                if name == hook["name"]:
                    self.hooks[name] = hook

    def _save(self):                                  # caller holds the lock
        if not self.channel:
            return
        tmp = self.channel / f".{SAVED}.{os.getpid()}.tmp"
        try:
            tmp.write_text(json.dumps({"counter": self.counter, "hooks": self.hooks}, ensure_ascii=False,
                                      default=_json_default))
            tmp.replace(self.channel / SAVED)
        except OSError as error:
            print(f"tool_server: queue hooks / ids not saved: {error}", file=sys.stderr)

    # -- reports -------------------------------------------------------------------------------------------------
    def _report_loop(self):
        while True:
            item, dropped = self.reports.get()
            try:
                self._send_report(item, dropped)
            except Exception as error:                # noqa: BLE001 -- the loop goes on (a full disk, ...)
                print(f"tool_server: queue report {item.label} not written: {error}", file=sys.stderr)
            finally:
                with self.cond:
                    self.unreported -= 1
                    self._state()
                    self.cond.notify_all()

    def _send_report(self, item, dropped):
        try:
            report = self._report(item, dropped)
        except Exception as error:                    # noqa: BLE001 -- a report always goes out
            report = {"text": f"[queue report] {item.label}: ok={item.result.get('ok')} (report failed: {error})",
                      "jpeg": None}
        report.update(kind="queue_report", robot=self.robot, id=item.id, name=item.name,
                      ok=bool(item.result.get("ok")), error_code=item.result.get("error_code"),
                      error=item.result.get("error"), t0=item.t0, t1=item.t1)
        jpeg = report.pop("jpeg", None)
        hook_images = report.pop("hook_images", None) or []
        if self.channel:
            name = f"report-{time.time_ns()}-{os.getpid()}-{item.id}"
            report["image"] = None
            if jpeg:
                (self.channel / f"{name}.jpg").write_bytes(jpeg)
                report["image"] = str(self.channel / f"{name}.jpg")
            if hook_images:
                saved_hooks = []
                for idx, (hlabel, hjpeg) in enumerate(hook_images, 1):
                    hp = self.channel / f"{name}-hook-{idx}.jpg"
                    hp.write_bytes(hjpeg)
                    saved_hooks.append({"label": hlabel, "image": str(hp)})
                report["hook_images"] = saved_hooks
            tmp = self.channel / f".{name}.tmp"
            tmp.write_text(json.dumps(report, ensure_ascii=False, default=_json_default))
            tmp.replace(self.channel / f"{name}.json")
        else:
            with self.cond:
                self.pending.append((report["text"], f"{item.label} cameras", jpeg))
                for hlabel, hjpeg in hook_images:
                    self.pending.append((None, f"{item.label} {hlabel}", hjpeg))

    def _eval_hsv_3d_hook(self, hook, frame):
        """All the hsv_range pixels of ``frame`` (no table filter): its largest HSV_HOOK_OBJECTS components with 3D
        points, in both base frames."""
        from robot import rgbd
        require_rgbd(frame, hook["cam"])
        parts = []
        for _, mask in rgbd.hsv_components(frame.rgb, hook["hsv_range"], HSV_HOOK_MIN_PX):
            summary = rgbd.region_summary(frame.points(mask, frame="world"), frame.geometry)   # measure_3d's wording
            if not summary["n"]:
                continue
            parts.append(f"#{len(parts) + 1} n={summary['n']} " + ", ".join(
                f"{s} center {_fmt_xyz(summary[s]['center'])} lo {_fmt_xyz(summary[s]['lo'])} "
                f"hi {_fmt_xyz(summary[s]['hi'])}" for s in _common.SIDES))
            if len(parts) >= HSV_HOOK_OBJECTS:
                break
        if not parts:
            return f"[after_motion {hook['name']}] no matching 3D object"
        return f"[after_motion {hook['name']}] " + "; ".join(parts)

    def _eval_tool_hook(self, hook, hook_frames, obs, merged_arms):
        tool_name = hook["tool"]
        if tool_name in FIXED_TOOLS:
            raise ValueError(f"{tool_name!r} is a fixed server tool")
        module = load_skill(tool_name, strict=True)
        if bool(module.SPEC.get("moves_robot")):
            raise ValueError(f"tool {tool_name!r} has moves_robot=True; cannot run as a post-motion hook")

        params = inspect.signature(module.run).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        call_kwargs = copy.deepcopy(hook.get("args") or {})
        if "robot" in params:
            call_kwargs.setdefault("robot", self.robot)
        elif not has_var_kw:
            call_kwargs.pop("robot", None)
        want_image = bool(hook.get("return_image"))     # the skill's run() keyword stays return_images
        if "return_images" in params:
            call_kwargs["return_images"] = want_image
        else:
            call_kwargs.pop("return_images", None)

        explicit = {k for k, p in params.items()
                    if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)}
        if "frames" in explicit:
            call_kwargs["frames"] = hook_frames
        if "obs" in explicit:
            call_kwargs["obs"] = copy.deepcopy(obs)
        if "arms" in explicit:
            call_kwargs["arms"] = copy.deepcopy(merged_arms)
        if "geometry" in explicit:
            call_kwargs["geometry"] = hook_frames.geometry

        res, dt = self._bounded(hook["name"], lambda: module.run(**call_kwargs))
        hook_jpeg = extract_skill_jpeg(res) if want_image else None
        return _format_tool_hook_output(hook["name"], res, dt, has_image=hook_jpeg is not None), hook_jpeg

    def _bounded(self, name, fn):
        """The hook ``name``'s ``fn()`` in a thread of its own (read-only: no move), waited for HOOK_TIMEOUT_S -> (its
        value, seconds).  Raises what it raised, or RuntimeError on a timeout -- or at once, without starting it again,
        while its thread from an earlier report (which timed out) still runs."""
        earlier = self.hook_threads.get(name)
        if earlier is not None and earlier.is_alive():
            raise RuntimeError("still running from an earlier report")
        box = {}

        def target():
            _common.local.hook_readonly = True
            try:
                box["value"] = fn()
            except BaseException as exc:               # noqa: BLE001
                box["exc"] = exc
            finally:
                _common.local.hook_readonly = False

        t0 = time.monotonic()
        worker = self.hook_threads[name] = threading.Thread(target=target, daemon=True, name=f"hook-{name}")
        worker.start()
        worker.join(HOOK_TIMEOUT_S)
        if worker.is_alive():
            raise RuntimeError(f"timed out after {HOOK_TIMEOUT_S:g}s")
        if "exc" in box:
            exc = box["exc"]
            raise exc if isinstance(exc, Exception) else RuntimeError(f"{type(exc).__name__}: {exc}")
        return box.get("value"), time.monotonic() - t0

    def _run_hooks(self, hooks, obs, arms, session, obs_error):
        if obs is None or session is None:
            return [f"[after_motion {h['name']}] unavailable ({obs_error or 'no observation'})" for h in hooks], []

        hook_frames = HookFrames(self.robot, obs, session)
        merged_arms = observed_arms(obs, arms)
        out, hook_images = [], []
        for hook in hooks:
            try:
                if hook["kind"] == "tool":
                    line, hjpeg = self._eval_tool_hook(hook, hook_frames, obs, merged_arms)
                    out.append(line)
                    if hjpeg is not None:
                        hook_images.append((f"after_motion {hook['name']}", hjpeg))
                else:
                    def builtin(hook=hook):
                        return self._eval_hsv_3d_hook(hook, hook_frames.get(hook["cam"]))
                    out.append(self._bounded(hook["name"], builtin)[0])
            except Exception as exc:                  # noqa: BLE001 -- never break a queue report
                out.append(f"[after_motion {hook['name']}] unavailable ({exc})")
        return out, hook_images

    def _report(self, item, dropped):
        r = item.result
        how = "ok" if r.get("ok") else f"FAILED {r.get('error_code')}: {r.get('error')}"
        arm = item.args.get("arm") if isinstance(item.args.get("arm"), str) else None
        lines = [f"[queue report] {item.label}{' ' + arm if arm else ''}: {how}"]
        include_image = getattr(item, "include_image", True)
        jpeg = None
        arms_reported = False
        try:                                          # the daemon's 5 Hz measurement; the current snapshot's cameras
            session = self.session()
            status = session.status(monitor=True)
            arms = status.get("measured") or {}
            if item.name == GRIPPER and r.get("ok") and not include_image and arm in _common.SIDES:
                # the arms did not move (one action at a time): their poses are the previous report's
                lines.append(f"{arm} gripper {agent_value((arms.get(arm) or {}).get('gripper'))}"
                             f"{_grip_state(status, arm)}")
            else:
                lines.append("arms now: " + "; ".join(
                    f"{s} {agent_value((arms.get(s) or {}).get('pose'))} gripper "
                    f"{agent_value((arms.get(s) or {}).get('gripper'))}{_grip_state(status, s)}"
                    for s in _common.SIDES))
            arms_reported = True
            if include_image:
                jpeg = camera_strip((session.observe(wait=0) or {}).get("images") or {})
        except Exception as error:                    # noqa: BLE001
            if not arms_reported:
                lines.append(f"arms now: unknown ({error})")
        hook_images = []
        if item.snapshot:                             # (hooks, obs, arms, session, error) as the item ended
            hook_lines, hook_images = self._run_hooks(*item.snapshot)
            lines.extend(hook_lines)
        lines.append(f"[queue] {self.summary()}")
        if item.stopped:
            why, gone = item.stopped
            lines.append(f"[queue] stopped while it ran: {why}" + (f"; dropped: {', '.join(gone)}" if gone else ""))
        if dropped:
            lines.append(f"[queue] dropped: {', '.join(dropped)} (they were planned on {item.label})")
        said = outcome(item.name, r)
        if said:
            lines.append(f"outcome: {said}")
        return {"text": "\n".join(lines), "jpeg": jpeg, "hook_images": hook_images}

    def take_pending(self):
        with self.cond:
            out, self.pending = self.pending, []
        return out

    def _watch(self):
        """The orchestrator's stop (a phase that ends): <channel>/stop.request."""
        request = self.channel / "stop.request"
        while True:
            time.sleep(POLL_S)
            if request.exists():
                try:
                    why = request.read_text().strip() or "stopped by the orchestrator"
                    request.unlink()
                except OSError:
                    continue
                self.stop(why)


def _end(end):
    """A planned end {arm: {"pose", "gripper"}} as the agent reads it (None stays None)."""
    return None if end is None else {s: {"pose": _common.rounded(v.get("pose"), 5), "gripper": v.get("gripper")}
                                     for s, v in end.items()}


_QUEUES, _LOCK = {}, threading.Lock()


def queue_for(robot):
    """The robot's queue (``robot`` None: the only live session daemon), created on first use."""
    robot = _common.pick_robot(robot)
    with _LOCK:
        if robot not in _QUEUES:
            _QUEUES[robot] = ActionQueue(robot, os.environ.get(CHANNEL_ENV))
        return _QUEUES[robot]


def take_pending():
    """Reports nobody pushed (no channel): [(text, label, camera strip JPEG or None)] for the next tool result."""
    with _LOCK:
        queues = list(_QUEUES.values())
    return [report for q in queues for report in q.take_pending()]


# -- code: a motion skill's run() / CLI in a run (tools/_common.queued) ---------------------------------------------
def serve(robot, resolve):
    """Take code's motion calls into ``robot``'s queue: a thread accepts them on the abstract unix socket
    ``_common.queue_address(robot)`` (only in this network namespace: no sandbox with a network of its own, the
    writer's or the tools check's, reaches it), each carrying this run's key ``$COHERE_QUEUE_KEY`` (no key here: none is
    taken); ``resolve(name)`` -> (run, plan, schema) of a motion tool this server runs, else None.  From now on code in
    this process never goes through a queue (``_common.SERVING``).  -> the listening socket (shutdown() ends it)."""
    _common.SERVING = True
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    threading.Thread(target=_accept, args=(queue_for(robot), listener, _common.queue_address(robot), resolve,
                                           os.environ.get(_common.QUEUE_KEY_ENV)),
                     daemon=True, name=f"queue-code-{robot}").start()
    return listener


def _accept(q, listener, address, resolve, key):
    said = False
    while True:                                   # held while the last tools server of this robot still runs (S1's
        try:                                      # CLI restarting): ours once it is gone
            listener.bind(address)
            break
        except OSError as error:
            if error.errno != errno.EADDRINUSE:   # closed
                return
            if not said:
                print(f"tool_server: {q.robot}'s action queue for code is held by another tools server: taking it "
                      "over once that one is gone", file=sys.stderr)
                said = True
            time.sleep(0.5)
    listener.listen()
    while True:
        try:
            conn, _ = listener.accept()
        except OSError:                           # closed
            return
        threading.Thread(target=_answer, args=(q, conn, resolve, key), daemon=True,
                         name=f"queue-call-{q.robot}").start()


def _answer(q, conn, resolve, key):
    """One call from code (``_common._through_queue``): a JSON line {tool, args, wait, dry_run, key} in; out one JSON
    line each: its dry run's result, or what queueing it returns (``queued``) and -- ``wait`` -- its result once it is
    over.  Without this run's ``key`` (another run's S1, a sandbox of another robot) nothing is taken."""
    def send(reply):
        conn.sendall(json.dumps(reply, ensure_ascii=False, default=_json_default).encode() + b"\n")
    with conn:
        conn.settimeout(30.0)                     # a caller that never sends its line
        try:
            request, items = json.loads(conn.makefile("rb").readline()), []
            if not isinstance(request, dict):
                return
            send(safe(lambda _: _take(q, request, resolve, items, key), {}))
            if items and request.get("wait"):
                send(q.wait_for(items[0]))
        except (OSError, ValueError):             # the caller went away, or sent no JSON line
            pass


def _take(q, request, resolve, items, key):
    if not (key and hmac.compare_digest(str(request.get("key") or "").encode(), key.encode())):
        raise SkillError(f"not queued: {q.robot}'s action queue takes code's calls from its own run only")
    tool = resolve(request.get("tool"))
    if tool is None:
        raise SkillError(f"{request.get('tool')!r} is no motion tool of this run's tools server")
    run, plan, schema = tool
    args = dict(request.get("args") or {})
    robot = args.pop("robot", None)
    if robot not in (None, q.robot):              # never on another robot than its queue's
        raise SkillError(run_refusal(robot) or f"robot={robot!r} is not this queue's robot ({q.robot})")
    if "robot" in schema["properties"]:
        args["robot"] = q.robot
    # Python additionally takes timing options which the motion tool validates itself.
    try:
        jsonschema.validate({k: v for k, v in args.items() if k not in ("duration_s", "timeout_s")}, schema)
    except jsonschema.ValidationError as error:
        raise SkillError(f"invalid arguments: {error.message}") from None
    if request.get("dry_run"):
        return q.preview(plan, args)
    added, _ = q.add([(request["tool"], run, plan, args)])
    items += added
    return q.queued(added)
