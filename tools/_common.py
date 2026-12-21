"""Shared validation, pose math, session access and motion dispatch.

Motion calls inside a run enter the authenticated action queue. The worker
waits for terminal state. Dry runs can update a thread-local plan without
sending any device commands. Post-motion hooks have read-only sessions.
TCP poses use [x, y, z, qw, qx, qy, qz] in metres in the arm's base frame.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time
import types
import uuid

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from robot.backend import RobotBackend  # noqa: E402
from robot.client import CAMERAS, TERMINAL, AgentSession, Bridge, RobotError, endpoints, run_refusal  # noqa: E402
from robot.motion import CONTACT_SPEED_MPS, quat_angle, state_tcp, unit  # noqa: E402
from robot.__main__ import daemon_alive  # noqa: E402

SIDES = ("left", "right")
REFERENCES = ("commanded", "measured")
MAX_DURATION_S = 60.0
QUEUE_WAIT_S = 600.0            # default wait for a run's queue, including admission
QUEUE_KEY_ENV = "COHERE_QUEUE_KEY"   # the run's key (coevolve: S1's environment, never an argv): its queue takes only that
SERVING = False                 # this process serves a run's action queue (action_queue.serve): code here never goes
                                # through it (a skill's thread of its own would wait for itself)
local = threading.local()       # per thread: plan = {arm: {"pose", "gripper"}} + moves (queue planning), abort = Event


# Stable ``error_code`` values of a failed result (tools/tools.md has the table); null when ok.
ERROR_CODES = ("INVALID_ARGS", "NO_SESSION", "ARM_BUSY", "IK_REJECTED", "COLLISION_RISK", "FENCE", "GRIPPER_FLOOR",
               "TARGET_JUMP", "OSCILLATION", "CONTACT", "NOT_SETTLED", "GEOMETRY_UNAVAILABLE", "NO_DEPTH",
               "DEPTH_UNAVAILABLE", "DEPTH_INVALID", "STALE", "TAKEN_OVER", "SESSION_ENDED", "CANCELLED", "TIMEOUT",
               "AUDIO_UNAVAILABLE", "AUDIO_BUSY", "AUDIO_EXPIRED", "DAEMON_ERROR")
TAKEOVER_MARKERS = ("taken_over", "takeover", "stopped externally", "session replaced")
BUSY_MARKERS = ("queue would exceed", "reset is running", "queue kept changing")   # daemon 409s that mean ARM_BUSY
BUSY_WAIT_S = 5.0                     # daemon_reference: wait this long for an action that is settling to end
ENDED_MARKERS = ("session is not active", "marked done")


class SkillError(Exception):
    """Bad input or a refusal before anything was sent; ``code`` is its ``error_code``."""

    def __init__(self, message, code="INVALID_ARGS"):
        super().__init__(message)
        self.code = code


def ended_code(reason):
    """A session-end reason -> TAKEN_OVER (a human on the web console / another owner) or SESSION_ENDED."""
    return "TAKEN_OVER" if any(marker in str(reason) for marker in TAKEOVER_MARKERS) else "SESSION_ENDED"


def robot_error_message(error):
    return clean(error.message if error.status else str(error))


def robot_error_code(error):
    """``error_code`` of a RobotError from the daemon API or a bridge."""
    if getattr(error, "code", None) in ERROR_CODES:
        return error.code
    if error.status == 408:
        return "TIMEOUT"
    if error.status == 409:
        if any(m in error.message for m in ENDED_MARKERS + TAKEOVER_MARKERS):
            return ended_code(error.message)
        return "ARM_BUSY" if any(m in error.message for m in BUSY_MARKERS) else "DAEMON_ERROR"
    if error.status == 400:
        return "INVALID_ARGS"
    return "DAEMON_ERROR"


# -- quaternion math (wxyz) ----------------------------------------------------------------------------------
def quat_mul(a, b):
    """Hamilton product a * b (as rotations: apply b first, then a)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw]


def quat_conj(q):
    return [q[0], -q[1], -q[2], -q[3]]


def axis_angle_quat(axis, angle_deg):
    """Unit quaternion of a right-hand rotation by ``angle_deg`` about ``axis``."""
    x, y, z = unit(list(axis))
    half = math.radians(angle_deg) / 2.0
    s = math.sin(half)
    return [math.cos(half), x * s, y * s, z * s]


def rotate_vector(q, v):
    """Rotate the 3-vector ``v`` by the unit quaternion ``q``."""
    _, x, y, z = quat_mul(quat_mul(q, [0.0, *v]), quat_conj(q))
    return [x, y, z]


def canonical(q):
    """Unit quaternion with w >= 0 (same rotation)."""
    q = unit(list(q))
    return [-v for v in q] if q[0] < 0 else q


def signed_like(q, like):
    """Unit ``q`` with the sign of ``like`` (q and -q are the same rotation): a result the agent compares with its
    input or the commanded pose keeps their sign, whatever canonical() did inside."""
    q = unit(list(q))
    return [-v for v in q] if sum(a * b for a, b in zip(q, like)) < 0 else q


def quat_to_rotvec_deg(q):
    """Rotation vector (axis * angle, degrees; angle in 0..180) of a quaternion."""
    w, x, y, z = canonical(q)
    norm = math.sqrt(x * x + y * y + z * z)
    if norm < 1e-12:
        return [0.0, 0.0, 0.0]
    angle = math.degrees(2.0 * math.atan2(norm, w))
    return [angle * v / norm for v in (x, y, z)]


# -- frames: a skill's components are (forward, left, up) along one frame's axes --------------------------------
# Unit axis of forward / left / up in the frame's own coordinates: base x / y / z; tool: TCP z (approach) / x / y.
FRAME_AXES = {"base": ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "tool": ((0, 0, 1), (1, 0, 0), (0, 1, 0))}


def frame_to_base(frame, reference_quat, components):
    """(forward, left, up) components along ``frame``'s axes (tool: the reference TCP axes) -> base-frame vector."""
    local = [sum(c * axis[i] for c, axis in zip(components, FRAME_AXES[frame])) for i in range(3)]
    return local if frame == "base" else rotate_vector(canonical(reference_quat), local)


def base_to_frame(frame, reference_quat, vector):
    """Inverse of ``frame_to_base``: base-frame vector -> its (forward, left, up) components.  For a rotation vector
    (of q_after * q_ref^-1) these are its roll / pitch / yaw about the frame's forward / left / up axes."""
    if frame == "tool":
        vector = rotate_vector(quat_conj(canonical(reference_quat)), vector)
    return [sum(v * a for v, a in zip(vector, axis)) for axis in FRAME_AXES[frame]]


# -- validation ----------------------------------------------------------------------------------------------
def number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SkillError(f"{name} must be a number (got {value!r})")
    value = float(value)
    if not math.isfinite(value):
        raise SkillError(f"{name} must be finite")
    return value


def vector(value, length, name):
    """``value`` as a list of ``length`` finite floats (SkillError otherwise)."""
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or len(value) != length:
        raise SkillError(f"{name} must be a {length}-element array (got {value!r})")
    return [number(v, f"{name}[{i}]") for i, v in enumerate(value)]


def check_options(arm, reference, duration_s, timeout_s):
    """-> (duration_s, timeout_s) as floats or None; SkillError on a bad option."""
    if arm not in SIDES:
        raise SkillError(f"arm must be 'left' or 'right' (got {arm!r})")
    if reference not in REFERENCES:
        raise SkillError(f"reference must be 'commanded' or 'measured' (got {reference!r})")
    if duration_s is not None:
        duration_s = number(duration_s, "duration_s")
        if not 0 < duration_s <= MAX_DURATION_S:
            raise SkillError(f"duration_s must be > 0 and <= {MAX_DURATION_S:g} s")
    if timeout_s is not None:
        timeout_s = number(timeout_s, "timeout_s")
        if timeout_s <= 0:
            raise SkillError("timeout_s must be > 0")
    return duration_s, timeout_s


# -- daemons, robots and the reference pose ------------------------------------------------------------------
def runtime_dir():
    """``COHERE_RUNTIME_DIR`` (read at call time), else ``<repo>/.runtime`` -- the same default as robot/client.py."""
    return Path(os.environ.get("COHERE_RUNTIME_DIR", str(REPO / ".runtime")))


def read_state(robot):
    try:
        state = json.loads((runtime_dir() / f"{robot}.json").read_text())
    except (OSError, ValueError):
        return None
    return state if isinstance(state, dict) else None


def live_robots():
    directory = runtime_dir()
    if not directory.is_dir():
        return []
    robots = []
    for path in sorted(directory.glob("*.json")):
        state = read_state(path.stem)
        if state and state.get("robot") == path.stem and daemon_alive(state):
            robots.append(path.stem)
    return robots


def pick_robot(robot):
    """``robot``, else ``$COHERE_ROBOT`` (a coevolve run's tools server: the run's robot, even when its daemon is gone and
    another robot's is live), else the single robot with a live session daemon.  In a run (``$COHERE_ROBOT`` set) another
    robot is refused: a fleet shares tools and cards, so a robot name written into one must not move another run's."""
    if refusal := run_refusal(robot):
        raise SkillError(refusal)
    if robot := robot or os.environ.get("COHERE_ROBOT"):
        return robot
    live = live_robots()
    if len(live) == 1:
        return live[0]
    if not live:
        raise SkillError("no live session daemon", "NO_SESSION")
    raise SkillError(f"several live session daemons ({', '.join(live)}); pass --robot")


_HOOK_READONLY_CONTROL_MSG = "post-motion hooks are read-only and cannot control the robot"
_HOOK_READONLY_MOVE_MSG = "post-motion hooks are read-only and cannot move the robot"
_UNQUEUED_MSG = "{name}() refused outside the action queue during a run"
MOTION_COMMANDS = frozenset(("move", "act", "submit", "reset", "reset_arms"))


class _ReadOnlyBackend(RobotBackend):
    """Expose observations and kinematics only, including the read-only IK and FK POSTs."""

    READS = frozenset(("/state", "/ik", "/preview", *(f"/camera/depth/{cam}" for cam in CAMERAS)))

    def __init__(self, backend, message):
        self._request, self._message = backend.request, message

    def request(self, method, path, body=None, timeout=None, raw=False):
        method = method.upper()
        if not ((method == "GET" and path.partition("?")[0] in self.READS)
                or (method == "POST" and path in ("/ik", "/fk"))):
            raise SkillError(self._message.format(name="backend.request"))
        return self._request(method, path, body, timeout=timeout, raw=raw)


class _ReadOnlySession:
    """A daemon session that refuses, nothing sent, the commands ``blocked`` and an API / bridge call other than GET
    (``message``): a post-motion hook's (the default) only reads; a run's outside its action queue (``attach``) reads,
    cancels and stops, never moves (``queued``: only the queue does).  A dry-run ``reset_arms`` reads the joints."""

    HOOK = MOTION_COMMANDS | {"cancel", "stop", "finish", "done", "start", "close"}

    def __init__(self, session, blocked=HOOK, message=_HOOK_READONLY_CONTROL_MSG):
        self._session, self._blocked, self._message = session, blocked, message
        self.backend = _ReadOnlyBackend(session.backend, message)

    def _refused(self, name, *args, **kwargs):
        if name == "reset_arms" and kwargs.get("dry_run"):
            return self._session.reset_arms(*args, **kwargs)
        raise SkillError(self._message.format(name=name), "INVALID_ARGS")

    def api(self, method, path, body=None, **kwargs):
        if str(method).upper() != "GET":
            self._refused("api")
        return self._session.api(method, path, body=body, **kwargs)

    def bridge(self, method, path, body=None, **kwargs):
        if str(method).upper() != "GET":
            self._refused("bridge")
        return self._session.bridge(method, path, body=body, **kwargs)

    def cameras(self, names=None, depth=True, roi=None, geometry=None, after=None, wait=10.0):
        from robot import rgbd
        return rgbd.grab(self._session.robot, names, depth=depth, roi=roi, session=self,
                         geometry=geometry, after=after, wait_s=wait)

    def __getattr__(self, name):
        if name in self._blocked:
            return functools.partial(self._refused, name)
        return getattr(self._session, name)


def attach(robot, state):
    """AgentSession attached to the robot's daemon (api url, token, owner from ``.runtime/<robot>.json``); read-only in
    a post-motion hook, without motion commands in a run outside the action queue (``_ReadOnlySession``)."""
    if state.get("default_bridge_url") and state.get("token_file"):
        session = AgentSession(robot, api_url=state.get("api_url"), bridge_url=state["default_bridge_url"],
                               token_file=state["token_file"], owner=state.get("owner"))
    else:
        session = AgentSession(robot, api_url=state.get("api_url"), owner=state.get("owner"))
    if getattr(local, "hook_readonly", False):
        return _ReadOnlySession(session)
    if os.environ.get("COHERE_ROBOT") and not in_queue():
        return _ReadOnlySession(session, MOTION_COMMANDS, _UNQUEUED_MSG)
    return session


def daemon_reference(session, arm, source, field="pose"):
    """-> (pose or gripper, note).  ``commanded``: the start pose of the next action.  The daemon runs one action at a
    time (a submit while another is not over is ARM_BUSY): an action whose frames are out but whose settle check still
    runs is waited for (<= BUSY_WAIT_S); one still sending frames, or not over by then, is ARM_BUSY here."""
    status = session.status()
    for _ in range(10):                             # a hold frame after a rejection drains within ~0.1 s
        if not status.get("queue_frames") or (status.get("current_action") or {}).get("state") not in TERMINAL:
            break
        time.sleep(0.1)
        status = session.status()
    if not status.get("active"):
        reason = (status.get("ended") or {}).get("reason")
        raise SkillError(f"session is not active ({status.get('state')}" + (f": {reason}" if reason else "")
                         + ")", ended_code(reason))
    current = status.get("current_action") or {}
    if current.get("id") and current.get("state") not in TERMINAL and not status.get("queue_frames"):
        deadline = time.monotonic() + BUSY_WAIT_S   # settling: over within the daemon's 3 s settle timeout
        while current.get("state") not in TERMINAL and time.monotonic() < deadline:
            current = session.api("GET", f"/action/{current['id']}?wait=0.5", monitor=True)
        status = session.status()
    queued = int(status.get("queue_frames") or 0)
    if queued or (current.get("id") and current.get("state") not in TERMINAL):
        raise SkillError(f"arm busy with {current.get('id')} ({current.get('state')}, {queued} frames queued)", "ARM_BUSY")
    value = ((status.get(source) or {}).get(arm) or {}).get(field)
    if value is None or (field == "pose" and len(value) != 7):
        raise SkillError(f"daemon status has no {source} {field} for the {arm} arm", "DAEMON_ERROR")
    return ([float(v) for v in value] if field == "pose" else float(value)), None


def state_reference(robot, arm, field="pose"):
    """Measured TCP (or gripper) read-only through the configured backend (``GET /state`` only)."""
    default = endpoints(robot)
    state = Bridge(default["bridge_url"], default["token_file"], timeout=5.0).request("GET", "/state", timeout=5.0)
    try:
        pose, grip = state_tcp(state, arm)
    except (KeyError, TypeError, ValueError) as error:
        raise SkillError(f"device /state has no usable tcp.{arm} ({error})",
                         "DAEMON_ERROR") from None
    value = pose if field == "pose" else grip
    if value is None:
        raise SkillError(f"device /state has no tcp.{arm}.grip", "DAEMON_ERROR")
    return value, f"no live session daemon: measured {field} from GET /state"


def rounded(values, digits=6):
    if values is None or isinstance(values, (int, float)):
        return None if values is None else round(float(values), digits)
    return [round(float(v), digits) for v in values]


def blank_result(spec, **values):
    """Every output field, in the documented order (``ok`` False until the skill succeeds)."""
    result = {"ok": False, "skill": spec["name"], "version": spec["version"], "robot": None, "arm": None,
              "frame": None, "input": None, "reference": None, "target": None, "dry_run": False, "action": None,
              "measured_after": None, "achieved": None, "obs_seq": None, "images": None, "duration_s": None,
              "error": None, "error_code": None}
    result.update(values)
    return result


def log_run(result):
    """Append one JSON line to ``<runtime>/tool_runs/<YYYYMMDD>.jsonl`` (best effort; not while the queue plans)."""
    if getattr(local, "plan", None) is not None:
        return
    try:
        directory = runtime_dir() / "tool_runs"
        directory.mkdir(parents=True, exist_ok=True)
        metrics = {key: result.get(key) for key in ("skill", "robot", "duration_s", "dry_run", "ok", "error_code")}
        line = json.dumps({"time": time.time(), "action": True if result.get("action") else None, **metrics})
        with open(directory / f"{time.strftime('%Y%m%d')}.jsonl", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass


def _action_summary(submitted, final):
    action = {"id": submitted.get("id"), "state": "submitted", "settled": None, "residual": None,
              "stretched": submitted.get("stretched"), "joint_space": submitted.get("joint_space") or None,
              "eta_s": submitted.get("eta_s"),
              "planned_duration_s": submitted.get("planned_duration_s"), "gripper_stalled": None, "note": None,
              "error": None}
    if final:
        action.update(state=final.get("state"), settled=final.get("settled"), residual=final.get("residual"),
                      gripper_stalled=final.get("gripper_stalled"), note=final.get("note"), error=final.get("error"),
                      planned_duration_s=final.get("planned_duration_s"))
    return action


# The daemon's texts name its internal ids (robot/daemon.py, for its log): "device rejected <arm> target <command id>
# (<device code>): why" (the arm is the move's own, the code the error_code), "an earlier target was rejected
# (<command id>)", "an earlier action failed (<action id>)" -> without them (clean)
DEVICE_REJECTED = re.compile(r"\bdevice rejected (?:left|right) target \S+ \([^)]*\)(?=: )")
EARLIER = re.compile(r"\b(an earlier (?:target was rejected|action failed)) \([^)]*\)")


def clean(error):
    """A daemon error as the agent reads it (a report's FAILED line, status' current_action): no internal ids."""
    return EARLIER.sub(r"\1", DEVICE_REJECTED.sub("device rejected", error or ""))


def _failure(action, arm, code=None):
    """-> (error, error_code) of a finished action, or (None, None) when it completed and settled.  ``code``: the
    daemon's ``error_code`` of the action (a station / device refusal, or a device fault: DAEMON_ERROR).  A failed
    action's error as is (no "action failed: "), without the daemon's internal ids (clean)."""
    state, error = action["state"], clean(action.get("error"))
    failed = error or "action failed: no reason given"
    if state != "completed" and code in ERROR_CODES:
        return failed if state == "failed" else f"action {state}: {error}", code
    if state == "failed":
        return failed, "IK_REJECTED" if "device rejected" in error else "DAEMON_ERROR"
    if state != "completed":
        if error.startswith("session ended: "):
            code = ended_code(error)
        elif "target was rejected" in error:
            code = "IK_REJECTED"
        elif "action failed" in error:
            code = "DAEMON_ERROR"
        else:
            code = "CANCELLED"
        return f"action {state}: {error or action.get('note') or 'no reason given'}", code
    if action["settled"] is not True:
        residual = (action["residual"] or {}).get(arm) or {}
        parts = ([f"measured TCP still {residual['position_mm']} mm / {residual.get('rotation_deg')} deg off the "
                  "target"] if residual.get("position_mm") is not None else [])     # (a gripper action: none)
        parts += [f"gripper {residual['gripper']} off"] if residual.get("gripper") is not None else []
        return f"not settled: {', '.join(parts) or 'residual unknown'} ({action['note'] or 'settle check failed'})", "NOT_SETTLED"
    return None, None


def move_tcp(spec, arm, prepare, plan, achieved, *, frame, field="pose", robot=None, duration_s=None,
             reference="commanded", dry_run=False, wait=True, timeout_s=None, until_contact=False):
    """One TCP move (``field`` "pose") or gripper move (``field`` "gripper") of one arm; -> the result dict (always;
    never raises; every run is logged; ``error_code`` set on failure).

    Only a CONTACT stop on an explicit contact move counts as contact. Refusals
    propagate unchanged and never trigger additional motion.

    ``prepare()`` validates the skill's own inputs -> ``input`` dict (raise SkillError on bad input).
    ``plan(reference)`` -> (absolute target pose / gripper opening, extra ``input`` fields).  ``achieved(reference,
    measured)`` -> the ``achieved`` dict.  The target goes out through ``AgentSession.move`` as that one field
    (a pose move never commands the gripper; a gripper move keeps the arm at its commanded pose).
    """
    started = time.monotonic()
    result = blank_result(spec, robot=robot, arm=arm, frame=frame, dry_run=bool(dry_run))
    try:
        if not dry_run and getattr(local, "plan", None) is None and getattr(local, "hook_readonly", False):
            raise SkillError(_HOOK_READONLY_MOVE_MSG, "INVALID_ARGS")
        result["input"] = prepare()
        duration_s, timeout_s = check_options(arm, reference, duration_s, timeout_s)
        result["input"].update(duration_s=duration_s, reference=reference)
        robot = result["robot"] = pick_robot(robot)
        state = read_state(robot)
        planned = getattr(local, "plan", None) if dry_run else None
        if planned is not None:                     # the queue plans: start where the queued actions leave the arm
            session, ref_pose, note, source = None, planned[arm][field], None, "plan"
        elif daemon_alive(state):
            session = attach(robot, state)
            ref_pose, note = daemon_reference(session, arm, reference, field)
            source = reference
        elif dry_run:
            session = None
            ref_pose, note = state_reference(robot, arm, field)
            source = "state"
        else:
            raise SkillError(f"{robot} has no live session daemon", "NO_SESSION")
        result["reference"] = {"source": source, field: rounded(ref_pose)}
        if note:
            result["reference"]["note"] = note
        target, extra = plan(ref_pose)
        result["input"].update(extra or {})
        target = result["target"] = rounded(target)
        if dry_run:
            if planned is not None:
                planned[arm][field] = target
                # an until_contact move stops where it touches, short of its target: the plan from here on is not
                # exact (the queue counts it exact only with moves > 0; -inf stays below 0 whatever follows)
                local.moves = -math.inf if until_contact and field == "pose" else getattr(local, "moves", 0) + 1
            result["ok"] = True
            return result
        if until_contact and field == "pose":
            slow = math.dist(target[:3], ref_pose[:3]) / CONTACT_SPEED_MPS
            duration_s = max(duration_s or 0.0, slow) or None
            result["input"].update(duration_s=duration_s, until_contact=True)
        abort = getattr(local, "abort", None)
        if abort is not None and abort.is_set():
            raise SkillError("not sent: the action queue was stopped", "CANCELLED")
        action_id = f"{spec['name']}-{uuid.uuid4().hex[:12]}"
        flow = getattr(local, "flow", None) if wait else None
        if flow is None:
            reply = session.move(arm, duration_s=duration_s, wait=wait, timeout=timeout_s, id=action_id,
                                 until_contact=until_contact, **{field: target})
        else:
            reply = _flow_move(session, arm, field, target, duration_s, action_id, until_contact=until_contact)
        action = result["action"] = _action_summary(reply["submitted"], reply.get("action"))
        if not wait and _cancel_if_stopped(session):
            raise SkillError(f"cancelled: the action queue stopped while sending {action_id}", "CANCELLED")
        if not wait:
            result["ok"] = bool(reply["submitted"].get("ok", True))
            return result
        obs = reply.get("obs")
        after = (((obs or {}).get("arms") or {}).get(arm) or {}).get(field)
        if obs:
            result["obs_seq"], result["images"] = obs.get("seq"), obs.get("images")
        if after is None:
            try:
                after = ((session.status(monitor=True).get("measured") or {}).get(arm) or {}).get(field)
            except RobotError:
                after = None
        if after is not None:
            after = [float(v) for v in after] if field == "pose" else float(after)
            result["measured_after"] = rounded(after)
            result["achieved"] = achieved(ref_pose, after)
            if field == "pose" and isinstance(result["achieved"], dict):
                result["achieved"]["target_error_mm"] = round(1000.0 * math.dist(after[:3], target[:3]), 2)
        result["error"], result["error_code"] = _failure(action, arm, (reply.get("action") or {}).get("error_code"))
        if until_contact and field == "pose":
            result["contact"] = action["state"] == "failed" and result["error_code"] == "CONTACT"
            if result["contact"]:                   # stopped at the contact: what was asked for
                result["error"], result["error_code"] = None, None
        result["ok"] = result["error"] is None
        return result
    except SkillError as error:
        result["error"], result["error_code"] = str(error), error.code
        return result
    except RobotError as error:
        result["error"], result["error_code"] = robot_error_message(error), robot_error_code(error)
        return result
    except Exception as error:          # a skill never raises: report the unexpected as a failed run
        result["error"] = f"internal error: {type(error).__name__}: {error}"
        result["error_code"] = "DAEMON_ERROR"
        return result
    finally:
        result["duration_s"] = round(time.monotonic() - started, 3)
        log_run(result)


def _cancel_if_stopped(session):
    """Right after a submit: did the queue's stop come between the abort check and the submit (its cancel then found
    nothing of this move)?  Cancel it now.  -> True when it did."""
    abort = getattr(local, "abort", None)
    if abort is None or not abort.is_set():
        return False
    session.cancel()
    return True


def _flow_move(session, arm, field, target, duration_s, action_id, until_contact=False):
    """Keep following the action even if its original caller's wait has expired."""
    submitted = session.move(arm, duration_s=duration_s, wait=False, id=action_id, until_contact=until_contact,
                             **{field: target})["submitted"]
    _cancel_if_stopped(session)                      # then followed to its end: cancelled / interrupted
    current, started = submitted["id"], time.monotonic()
    deadline = started + float(submitted.get("eta_s") or 0) + 60.0
    while True:
        status = session.api("GET", f"/action/{current}?wait=0.1", timeout=session.timeout + 1.0)
        if status["state"] in TERMINAL:
            obs = None
            if status["state"] == "completed" and status.get("completion_obs_seq") is not None:
                try:
                    obs = session.observation(status["completion_obs_seq"])
                except RobotError:
                    pass
            return {"submitted": submitted, "action": status, "obs": obs}
        if time.monotonic() > deadline:
            raise RobotError(408, f"action {current} still {status['state']} after {deadline - started:.0f} s; it may "
                                  "still be moving")


# -- the action queue from code (a run: $COHERE_ROBOT) --------------------------------------------------------------
def in_queue():
    """Does this thread run for the tool_server's action queue: its worker (``local.flow``), its planning
    (``local.plan``, a dry run from code too) or a post-motion hook?"""
    return (getattr(local, "flow", None) is not None or getattr(local, "plan", None) is not None
            or getattr(local, "hook_readonly", False))


def queue_address(robot):
    """``robot``'s action queue for code (tool_server/action_queue.serve): an abstract unix socket, one per robot and
    runtime directory.  Abstract sockets live in a network namespace: S1's Bash sandbox (the host's network) reaches
    it, a sandbox with a network of its own (the writer's, the tools check: --unshare-all) never does."""
    return f"\0cohere-queue-{robot}-{hashlib.sha1(str(runtime_dir().resolve()).encode()).hexdigest()[:12]}"


def queued(spec, run):
    """The motion skill ``spec``'s ``run`` as code calls it: in a run, outside the action queue, through the queue
    (``_through_queue``); else ``run`` itself: outside a run; in the queue's worker, planning and hooks; anywhere in the
    tools server's process (``SERVING``: a skill's thread of its own there moves nothing, ``attach``)."""
    @functools.wraps(run)
    def run_queued(*args, **kwargs):
        if not os.environ.get("COHERE_ROBOT") or in_queue() or SERVING:
            return run(*args, **kwargs)
        return _through_queue(spec, run, args, kwargs)
    run_queued.unqueued = run
    return run_queued


def queue_run(namespace):
    """The run() of the motion skill whose globals ``namespace`` are -> ``queued`` (once): only a skill of the ``tools``
    package's directories, as the tools server runs the skill of that name from its library.  Any other -- one in
    tools/.scratch/, a copy elsewhere -- runs here: in a run its own moves are refused, the skills it calls queued."""
    spec, run = namespace.get("SPEC"), namespace.get("run")
    where = Path(namespace.get("__file__") or "/").absolute().parent.resolve()   # a package's: tools/<name>/
    library = {Path(p).resolve() for p in getattr(sys.modules.get(__package__ or ""), "__path__", ())}
    ours = where in library or where.parent in library and where.name != ".scratch"
    if ours and isinstance(spec, dict) and spec.get("moves_robot") and isinstance(spec.get("name"), str) \
            and callable(run) and not hasattr(run, "unqueued"):
        namespace["run"] = queued(spec, run)


def _plain(value):
    if hasattr(value, "tolist"):                     # numpy: a pose computed by the script
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON")


def _through_queue(spec, run, args, kwargs):
    """A motion skill called by code in a run goes into the run's action queue (the tool_server's, at
    ``queue_address``) as an MCP motion call does, its end report pushed to the agent as for one.  ``wait`` (default):
    -> once its action is over, the result of the run the queue executed (the dict a direct run returns), or how it
    was dropped (CANCELLED); ``wait=False``: -> at once what a motion tool call returns (``queued``, ``queue``,
    ``planned_end``); ``dry_run``: -> its dry run from where the queue leaves the arms (``reference.source`` "plan"),
    nothing queued.  Never around the queue: without it the call fails, nothing sent.  The call carries the run's key
    (``QUEUE_KEY_ENV``): a queue takes only its own run's calls."""
    bound = inspect.signature(run).bind(*args, **kwargs)        # a TypeError as run() would raise it
    call = {}
    for name, value in bound.arguments.items():
        param = bound.signature.parameters[name]
        kind = param.kind
        if kind == inspect.Parameter.VAR_KEYWORD:
            call.update(value)
        elif kind != inspect.Parameter.VAR_POSITIONAL:
            if value is not None or param.default is not None:
                call[name] = value
        elif value:
            raise TypeError(f"{spec['name']}: pass keyword arguments for *{name} (the action queue takes names)")
    bound.apply_defaults()
    wait = bool(call.pop("wait", bound.arguments.get("wait", True)))
    dry_run = bool(call.pop("dry_run", bound.arguments.get("dry_run", False)))
    result = blank_result({"version": None, **spec}, robot=call.get("robot"), arm=call.get("arm"), dry_run=dry_run)
    limit = QUEUE_WAIT_S
    try:
        if wait and not dry_run and call.get("timeout_s") is not None:
            limit = number(call["timeout_s"], "timeout_s")
            if limit <= 0:
                raise SkillError("timeout_s must be > 0")
        robot = result["robot"] = pick_robot(call.get("robot"))
        request = json.dumps({"tool": spec["name"], "args": call, "wait": wait and not dry_run, "dry_run": dry_run,
                              "key": os.environ.get(QUEUE_KEY_ENV)}, default=_plain) + "\n"
    except SkillError as error:
        return {**result, "error": str(error), "error_code": error.code}
    except (TypeError, ValueError) as error:
        return {**result, "error": f"an argument is not plain JSON ({error}): pass numbers, strings, lists, dicts",
                "error_code": "INVALID_ARGS"}
    queued_id = None
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        deadline = time.monotonic() + limit
        sock.settimeout(min(limit, threading.TIMEOUT_MAX))
        try:
            sock.connect(queue_address(robot))
        except OSError as error:
            if not daemon_alive(read_state(robot)):
                return {**result, "error": f"{robot} has no live session daemon",
                        "error_code": "NO_SESSION"}
            return {**result, "error": f"{robot}'s action queue is not reachable ({error.strerror or error})",
                    "error_code": "DAEMON_ERROR"}
        try:
            sock.sendall(request.encode())
            with sock.makefile("rb") as lines:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError
                    sock.settimeout(min(remaining, threading.TIMEOUT_MAX))
                    reply = json.loads(lines.readline())
                    if queued_id is not None or dry_run or not wait or not reply.get("ok"):
                        break
                    queued_id = reply["queued"]
        except TimeoutError:
            which = f"#{queued_id}" if queued_id is not None else "the action"
            return {**result, "queued": queued_id, "error_code": "TIMEOUT",
                    "error": f"queue wait exceeded {limit:g} s; {which} may still be pending or running"}
        except (OSError, ValueError):
            return {**result, "error_code": "DAEMON_ERROR", "error": "the action queue went away" + (
                f" before #{queued_id} ended: it may still run" if queued_id else "")}
    return reply if reply.get("ok") or "skill" in reply else {**result, **reply}


def pose_change(reference, after):
    """Frame-free size of a change: {translation_m, rotation_deg} from ``reference`` to ``after``."""
    delta = [a - b for a, b in zip(after[:3], reference[:3])]
    return {"translation_m": round(math.sqrt(sum(d * d for d in delta)), 5),
            "rotation_deg": round(math.degrees(quat_angle(unit(reference[3:]), unit(after[3:]))), 3)}


# -- SPEC + CLI ----------------------------------------------------------------------------------------------
MOVE_PARAMS = {
    "arm": {"type": "string", "enum": list(SIDES), "description": "which arm (device side names)"},
    "robot": {"type": "string", "description": "robot name; default: the only robot with a live "
                                               "session daemon"},
    "duration_s": {"type": "number", "exclusiveMinimum": 0, "maximum": MAX_DURATION_S,
                   "description": "motion time; stretched to the robot's speed caps (tools.md); default: as "
                                  "fast as the caps allow"},
    "reference": {"type": "string", "enum": list(REFERENCES), "default": "commanded",
                  "description": "pose the change is applied to: commanded = the start pose of the next action "
                                 "(last sent target); measured = current measured TCP"},
    "dry_run": {"type": "boolean", "default": False, "description": "compute and report the target, send nothing"},
    "wait": {"type": "boolean", "default": True, "description": "wait for the action to finish and settle"},
    "timeout_s": {"type": "number", "exclusiveMinimum": 0,
                  "description": "maximum blocking wait in seconds, including queue admission during a run"},
}


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise SkillError(f"{message} (see --help)")


def move_parser(spec, doc, reference=True):
    """argparse parser with the options every moving skill shares (``reference``: with ``--from``); the skill adds
    its own."""
    parser = _Parser(prog=f"python3 tools/{spec['name']}.py", description=doc,
                     formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--arm", required=True, choices=SIDES, help="left | right (device side names)")
    parser.add_argument("--robot", help="station name (default: the only robot with a live session daemon)")
    parser.add_argument("--duration", type=float, help="motion seconds (stretched to the speed caps)")
    if reference:
        parser.add_argument("--from", dest="reference", choices=REFERENCES, default="commanded",
                            help="reference pose: commanded (default, where the next action starts) or measured")
    parser.add_argument("--dry-run", action="store_true", help="compute and print the target; send nothing")
    parser.add_argument("--no-wait", action="store_true", help="return once submitted")
    parser.add_argument("--timeout", type=float, help="seconds to wait for the action")
    parser.add_argument("--spec", action="store_true", help="print the SPEC JSON and exit")
    return parser


def _attach_negative_values(parser, argv):
    """``--yaw-deg -1e1`` -> ``--yaw-deg=-1e1``: argparse would read a leading-minus value it cannot parse as a plain
    negative number (``-1e1``, ``-.5e-2``) as an option."""
    takes_value = {s for a in parser._actions if a.option_strings and a.nargs in (None, 1, "?")
                   for s in a.option_strings}
    out, index = [], 0
    while index < len(argv):
        token = argv[index]
        if token in takes_value and index + 1 < len(argv) and argv[index + 1].startswith("-"):
            try:
                float(argv[index + 1])
            except ValueError:
                pass
            else:
                out.append(f"{token}={argv[index + 1]}")
                index += 2
                continue
        out.append(token)
        index += 1
    return out


def cli(spec, parser, call, argv=None):
    """Run a skill's CLI: ``--spec`` prints SPEC; else ``call(args)`` -> result dict printed as one JSON line.
    Exit status 0 when ``ok``, else 1; argument errors are JSON results too (and logged)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--spec" in argv:
        print(json.dumps(spec, ensure_ascii=False))
        return 0
    try:
        args = parser.parse_args(_attach_negative_values(parser, argv))
    except SkillError as error:
        result = blank_result(spec, dry_run="--dry-run" in argv, error=str(error), error_code=error.code)
        log_run(result)
        print(json.dumps(result, ensure_ascii=False))
        return 1
    if spec.get("moves_robot"):                     # run as a script (__main__): its run() is queued too (queue_run)
        queue_run(getattr(call, "__globals__", {}))
    result = call(args)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("ok") else 1


# -- a relative step along the base or the tool frame (move_to_pose mode="relative"; touch) ------------------------
MAX_TRANSLATION_M = 0.25


def relative_xyz(frame, xyz, who):
    """Checked ``frame`` and ``xyz`` [dx, dy, dz] (None: 0) of ``who``'s relative step -> [dx, dy, dz] floats."""
    if frame not in FRAME_AXES:
        raise SkillError(f'{who} needs frame: "base" (the arm\'s base x / y / z) or "tool" (the TCP\'s own: forward '
                         "along the fingers, left, up)" + ("" if frame is None else f"; got {frame!r}"))
    step = [0.0, 0.0, 0.0] if xyz is None else vector(xyz, 3, "xyz")
    norm = math.hypot(*step)
    if norm > MAX_TRANSLATION_M:
        raise SkillError(f"|xyz| = {norm:.4g} m must be <= {MAX_TRANSLATION_M:g} m")
    return step


def turned(quat, frame, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0):
    """``quat`` turned by roll, then pitch, then yaw (degrees, right-hand rule) about ``frame``'s forward / left / up
    axes: tool (``quat``'s own TCP z / x / y) q * q_yaw * q_pitch * q_roll; base (x / y / z) q_yaw * q_pitch * q_roll
    * q.  -> canonical unit quaternion."""
    forward, left, up = FRAME_AXES[frame]
    turn = [1.0, 0.0, 0.0, 0.0]
    for axis, angle in ((up, yaw_deg), (left, pitch_deg), (forward, roll_deg)):
        if angle:
            turn = quat_mul(turn, axis_angle_quat(axis, angle))
    q = canonical(quat)
    return canonical(quat_mul(q, turn) if frame == "tool" else quat_mul(turn, q))


def relative_target(reference, frame, xyz, **angles):
    """``reference`` moved by ``xyz`` and turned by ``angles`` (``turned``) along ``frame`` -> (target pose, its
    quaternion with the reference's sign; the translation in the base frame)."""
    step = frame_to_base(frame, reference[3:], xyz)
    return ([p + d for p, d in zip(reference[:3], step)]
            + signed_like(turned(reference[3:], frame, **angles), reference[3:]), step)


def relative_change(frame, reference, after):
    """``reference`` -> ``after`` along ``frame``'s forward / left / up axes (tool: the reference TCP's): ([dx, dy, dz]
    metres, [roll, pitch, yaw] degrees = the rotation vector of q_after * q_ref^-1)."""
    turn = quat_mul(canonical(after[3:]), quat_conj(canonical(reference[3:])))
    return (base_to_frame(frame, reference[3:], [a - b for a, b in zip(after[:3], reference[:3])]),
            base_to_frame(frame, reference[3:], quat_to_rotvec_deg(turn)))


class _Skills(types.ModuleType):
    """The ``tools`` package (below): a skill module bound on it -- the import system does so once the module is
    loaded (``from tools import move_to_pose``, ``import tools.gripper``, ``from tools.touch import run``) -- has its
    run() queued (``queue_run``)."""

    def __setattr__(self, name, value):
        if isinstance(value, types.ModuleType):
            queue_run(vars(value))
        super().__setattr__(name, value)


_package = sys.modules.get(__package__ or "")
if type(_package) is types.ModuleType:              # imported as tools._common (a skill's CLI: ``cli``)
    for _module in list(vars(_package).values()):
        if isinstance(_module, types.ModuleType):
            queue_run(vars(_module))
    _package.__class__ = _Skills
