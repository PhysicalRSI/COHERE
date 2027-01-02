"""One owner-locked backend session, a motion queue and a loopback agent API."""
from __future__ import annotations

import base64
from collections import OrderedDict, deque
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import struct
import threading
import time
import traceback
from urllib.parse import parse_qs, urlsplit
import uuid

from . import audio, collision, fence, reach
from .backend import MONITOR_HEADER, RobotBackend, require_ack
from .geometry import WRIST_ARM, frame_intrinsics
from .client import (CAMERAS, RUNTIME_DIR, TERMINAL, Bridge, RobotError, command_seq,
                     device_summary, end_result, endpoints, read_token, reset_pose, run_refusal, wait_reset)
from .motion import (SIDES, Frame, Limits, RequestError, Target, action_limits, blend, interpolate, parse_action,
                     residual, state_grips, state_joints, state_tcp)

OBS_RING = 20
MAX_OBS_WAIT_S = 30.0
# A gripper counts as stalled on an object once it has stayed within 0.01 this long after moving toward its target
# (two equal readings in a row are not enough: the device can report one gripper value twice).
GRIP_STALL_S = 0.3
# Maximum skew between a camera frame and arm pose, and maximum depth fetch latency.
DEPTH_SYNC_S = 0.15
DEPTH_FETCH_S = 0.3
MAX_ACTION_WAIT_S = 60.0
MAX_BODY_BYTES = 1 << 20
ACTION_HISTORY = 200
BUSY_PHASES = ("connecting", "resetting", "disconnecting")
# Catch-up gate (the device rejects a target whose IK joints are > 0.35 rad from the measured joints: TARGET_JUMP): a
# frame with expected joints (``Frame.joints``: station-simulated or predicted) waits while they are more than
# MAX_TARGET_GAP_RAD from the measured joints; any other frame, and every frame of a contact probe, while the measured
# joints trail the tracked ones by more than MAX_TRACKING_LAG_RAD. Persistent lag ends the session.
MAX_TARGET_GAP_RAD = 0.30
MAX_TRACKING_LAG_RAD = 0.2
MAX_LAG_HOLD_S = 1.5
# Joint-speed pacing splits a too-fast step, and a still too-fast sub-step once more (the joints do not move evenly
# along a step near a singularity); bounded, since a jump that splitting does not shrink would add frames without end.
MAX_PACE_DEPTH = 2
# A predicted step this large inside one frame is an IK branch change (the device's own jump limit), not a speed
# problem: pacing leaves it alone, so the device still rejects it instead of the arm slowly sweeping the other branch.
MAX_PACE_STEP_RAD = 0.35
# Station check (submit): a new action's frames go through the station IK as the device will ask for them (7-27 ms a
# frame, so only when the local prediction says the IK branch may change on the way), and a leg on which it flips
# branch or refuses runs in joint space when that is safe.  Gate: a predicted frame that did not converge or steps >
# MAX_PACE_STEP_RAD, or a moving arm (start or any predicted frame) ...
GATE_LIMIT_RAD = 0.1        # ... with a joint moving this close to its limit (the continuous branch can end there)
GATE_WRIST_DEG = 15.0       # ... with its j4 and j6 axes this close to parallel (wrist singularity: they trade places)
GATE_SHOULDER_M = 0.08      # ... with its wrist centre this close to the j1 axis (shoulder singularity: j1 swings)
RESET_TIMEOUT_S, MAX_RESET_TIMEOUT_S = 60.0, 300.0   # in-session reset (POST /reset): wait for the device
# Backend refusal codes reported to callers.
PASSED_CODES = ("COLLISION_RISK", "OSCILLATION", "CONTACT", "FENCE", "GRIPPER_FLOOR", "TARGET_JUMP", "DAEMON_ERROR")
# Device PD guard states (``/state.guard.<side>.state``) that hold an arm themselves: no hold target is sent for them.
GUARD_STATES = {"oscillation": "OSCILLATION", "contact": "CONTACT"}


def log(message):
    print(time.strftime("%H:%M:%S ") + message, flush=True)


def rejection_code(code):
    return code if code in PASSED_CODES else "IK_REJECTED"


def refuse(verdicts):
    """RequestError 422 when a moving arm's guard verdict ({arm: ``fence.FenceGuard.guard`` verdict}) does not pass:
    a reject wins over a contact; the message covers each arm with the deciding kind (each verdict's ``why`` names its
    arm), the detail is the first such arm's verdict + ``arm`` + ``arms`` (every arm's that did not pass)."""
    bad = {side: v for side, v in verdicts.items() if v["verdict"] != fence.PASS}
    if not bad:
        return
    kind = fence.REJECT if any(v["verdict"] == fence.REJECT for v in bad.values()) else fence.CONTACT
    deciding = {side: v for side, v in bad.items() if v["verdict"] == kind}
    side, first = next(iter(deciding.items()))
    raise RequestError(422, "; ".join(v["why"] for v in deciding.values()), first["code"],
                       {**first, "arm": side, "arms": {s: dict(v) for s, v in bad.items()}})


def parse_preview(bundle, depth=None, full=None):
    """``GET /preview`` bundle ``[camera index u8][jpeg length u32 BE][jpeg]...`` -> {camera: jpeg bytes}.  Entries
    4..6 (``/preview?depth=``, a device with frame ids) are the depth PNGs of the same frames: put in ``depth``;
    entries 7..9 (``/preview?full=``) their full-resolution color JPEGs: put in ``full``."""
    images, i = {}, 0
    while i + 5 <= len(bundle):
        index, length = bundle[i], int.from_bytes(bundle[i + 1:i + 5], "big")
        data = bundle[i + 5:i + 5 + length]
        if len(data) != length:
            raise ValueError("truncated preview bundle")
        if index < len(CAMERAS):
            images[CAMERAS[index]] = bytes(data)
        elif depth is not None and 4 <= index < 4 + len(CAMERAS):
            depth[CAMERAS[index - 4]] = bytes(data)
        elif full is not None and 7 <= index < 7 + len(CAMERAS):
            full[CAMERAS[index - 7]] = bytes(data)
        i += 5 + length
    return images


def depth_frame(png):
    """The device's frame id in a depth PNG (tEXt ``frame``: {"captured_at", "sha256" of that frame's JPEG}), or None"""
    i = 8
    while i + 12 <= len(png) and png[i + 4:i + 8] != b"IDAT":
        length = int.from_bytes(png[i:i + 4], "big")
        if png[i + 4:i + 8] == b"tEXt":
            key, _, text = png[i + 8:i + 8 + length].partition(b"\0")
            if key == b"frame":
                try:
                    frame = json.loads(text)
                except ValueError:
                    return None
                return frame if isinstance(frame, dict) else None
        i += 12 + length
    return None


class _Bridge(RobotBackend):
    """The daemon's console bridge.  ``hold_targets`` (in-session reset): no POST /target goes out until
    ``release_targets`` (a frame the streamer still sends fails locally, like a lost one), and it waits for the
    /target requests already on their way -- a /target reaching the device after /reset is refused (409), which
    would end the session."""

    def __init__(self, backend):
        self.backend = backend
        self._gate = threading.Condition()
        self._held, self._in_flight = False, 0

    def request(self, method, path, body=None, timeout=None, raw=False):
        if path != "/target":
            return self.backend.request(method, path, body, timeout=timeout, raw=raw)
        with self._gate:
            if self._held:
                raise RobotError(0, "not sent: an in-session reset is running")
            self._in_flight += 1
        try:
            return self.backend.request(method, path, body, timeout=timeout, raw=raw)
        finally:
            with self._gate:
                self._in_flight -= 1
                self._gate.notify_all()

    def hold_targets(self, timeout):
        with self._gate:
            self._held = True
            return self._gate.wait_for(lambda: not self._in_flight, timeout)

    def release_targets(self):
        with self._gate:
            self._held = False


class Action:
    def __init__(self, id, session, hz, arms, grippers, frames_total, planned_duration_s, stretched, final,
                 joint_space=()):
        self.id, self.session, self.hz, self.arms, self.grippers = id, session, hz, arms, grippers
        self.frames_total, self.planned_duration_s, self.stretched = frames_total, planned_duration_s, stretched
        self.final = final                          # {side: Target} of the last frame
        self.joint_space = list(joint_space)        # legs run in joint space (the straight line flips the IK branch)
        self.submitted_at = time.time()
        self.state = "queued"
        self.frames_sent = 0
        self.frames_dropped = 0                     # intermediate frames whose /target failed (transport)
        self.started_at = self.all_sent_at = self.finished_at = None
        self.settle_started = None                  # monotonic time the last frame went out
        self.settle_previous = None                 # (measurement key, poses, grippers) of the last fresh sample
        self.grip_start = {}                        # side -> measured gripper when the first frame went out
        self.grip_still = {}                        # side -> (gripper, monotonic time it has stayed within 0.01 since)
        self.gripper_stalled = None
        self.last_device_time = None                # device server_time in the reply to the last frame
        self.completion_obs_seq = None
        self.error = self.note = None
        self.error_code = None                      # tools error_code of a failed / interrupted / cancelled action
        self.settled = None
        self.residual = None
        self.until_contact = False                  # POST /action until_contact: it may stop short (a contact)
        self.posed = arms                           # the arms a waypoint gives a pose (the others: gripper only)

    def as_dict(self):
        return {"id": self.id, "session": self.session, "state": self.state, "hz": self.hz, "arms": list(self.arms),
                "grippers": list(self.grippers),
                "frames_total": self.frames_total, "frames_sent": self.frames_sent,
                "frames_dropped": self.frames_dropped, "all_frames_sent": self.settle_started is not None,
                "settling": self.state == "executing" and self.settle_started is not None,
                "planned_duration_s": round(self.planned_duration_s, 3), "stretched": self.stretched,
                "joint_space": self.joint_space, "submitted_at": self.submitted_at, "started_at": self.started_at,
                "finished_at": self.finished_at, "completion_obs_seq": self.completion_obs_seq,
                "settled": self.settled, "residual": self.residual, "gripper_stalled": self.gripper_stalled,
                "gripper_residual": (None if not self.residual else
                                     {s: e.get("gripper") for s, e in self.residual.items()
                                      if e.get("gripper") is not None} or None), "note": self.note, "error": self.error,
                "error_code": self.error_code,
                "final_target": {side: self.final[side].as_dict() for side in SIDES}}


class SessionDaemon:
    def __init__(self, robot, instruction, *, bridge_url=None, token_file=None, backend: RobotBackend | None = None,
                 owner=None, idle_timeout=0.0, heartbeat_s=0.3, obs_hz=2.0, state_hz=5.0,
                 ring=OBS_RING, api_port=None, obs_dir=None, obs_keep=100, limits=None, bridge_grace_s=15.0, linger_s=1.0,
                 timeout=5.0):
        if refusal := run_refusal(robot):           # in a run, no daemon for another robot either
            raise RobotError(0, refusal, "INVALID_ARGS")
        if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 500:
            raise RobotError(0, "instruction must be 1..500 characters")
        self.robot = robot
        self.instruction = instruction.strip()
        if not (bridge_url and token_file):
            resolved = endpoints(robot)
            bridge_url = bridge_url or resolved["bridge_url"]
            token_file = token_file or resolved["token_file"]
        self.default_bridge_url = bridge_url.rstrip("/")
        self.token_file = Path(token_file)
        self.backend = backend or Bridge(bridge_url, token_file, timeout)
        self.owner = owner or f"cohere-agent:{robot}:{uuid.uuid4().hex[:8]}"
        self.label = f"cohere-agent {self.instruction[:40]}"
        self.idle_timeout = None if not idle_timeout else float(idle_timeout)
        self.heartbeat_s = float(heartbeat_s)
        self.obs_hz = float(obs_hz)
        self.state_hz = float(state_hz)
        self.api_port = int(os.environ.get("COHERE_AGENT_PORT") or 0) if api_port is None else int(api_port)
        self.obs_dir = Path(obs_dir) if obs_dir else RUNTIME_DIR / "obs" / robot
        self.obs_keep = int(obs_keep)         # snapshots whose JPEGs stay in obs_dir (all sessions together)
        self.limits = limits or Limits.from_env()
        self.bridge_grace_s = float(bridge_grace_s)
        self.linger_s = float(linger_s)
        self.timeout = float(timeout)

        self.cond = threading.Condition(threading.RLock())   # guards every field below
        self.state = "new"                    # new -> running -> ending -> ended
        self.bridge = None
        self.session_id = None
        self.started_at = None
        self.seq = 0
        self.ring = deque(maxlen=int(ring))
        self.queue = deque()
        self.actions = OrderedDict()
        self.action_ids = set()               # every action id of this session (command ids are "<id>-<n>")
        self.action_counter = 0
        self.generation = 0                   # bumps on cancel / abort
        self._motion_epoch = {side: 0 for side in SIDES}  # per arm: new action or reset since a pose was sampled
        self.commanded = None                 # {side: Target} last target sent (measured TCP at start)
        self.gripper_commanded = {side: False for side in SIDES}   # gripper only sent once the agent set it
        self.measured = None                  # {side: {"pose", "gripper"}} from the latest /state
        self.measured_observed_at = None      # device observed_at of that measurement
        self.latest_state = None
        self.latest_state_at = None
        self.rejections_seen = set()
        self.hold_counter = 0                 # hold<n>: the measured pose re-sent after a rejected target
        self.last_sent_action = None
        self.arm_model = collision.ArmModel.for_robot(robot)
        if self.arm_model is None:
            raise RobotError(0, f"No arm model configured for {robot!r}", "CONFIG")
        self.fence = fence.FenceGuard.for_robot(robot, arm_model=self.arm_model)
        self.queue_joints = None              # {side: joints} at the queue tail: station-simulated, else predicted
        self._ik = None
        self._station_lock = threading.Lock()
        self.guard_seen = set()               # (side, since) of device oscillation freezes already handled
        self.reset_phase = None               # in-session reset: "running" (POST /reset route), "resync" (until the
                                              # device is idle again: commanded <- measured TCP), else None
        self.done = self.done_after_queue = False
        self.last_error = None
        self.last_agent_at = None
        self.targets_sent = self.targets_failed = 0
        self.heartbeats_ok = self.heartbeats_failed = 0
        self.ended = None                     # {"reason", "kind", ...} once ending
        self._command_seq = 0
        self._capture_lock = threading.Lock()
        self._prune_lock = threading.Lock()
        self._end_requested = threading.Event()
        self._stopping = threading.Event()    # worker threads exit
        self._ended = threading.Event()       # end sequence done (requests sent)
        self._finished = threading.Event()    # API server closed too
        self._wake_monitor = threading.Event()
        self._snapshot_now = threading.Event()
        self._threads = {}
        self.server = None
        self.api_url = None
        self._token = None

    # -- lifecycle -------------------------------------------------------------------------------------------
    @property
    def alive(self):
        return self.state in ("running", "ending")

    def wait(self, timeout=None):
        return self._finished.wait(timeout)

    def start(self):
        """Route, preflight, /session start, threads, first snapshot.  Raises RobotError on refusal."""
        if self.state != "new":
            raise RobotError(0, "daemon already started")
        self._token = read_token(self.token_file)
        self.bridge = _Bridge(self.backend)
        state = self.bridge.state()
        self._preflight(state)
        commanded, measured = {}, {}
        for side in SIDES:
            try:
                pose, grip = state_tcp(state, side)
            except (KeyError, TypeError, ValueError) as error:
                raise RobotError(0, f"device /state has no usable tcp.{side} ({error}); is it connected?") from None
            if grip is None:
                raise RobotError(0, f"device /state reports no valid {side} gripper opening")
            commanded[side] = Target.from_pose(pose, grip)
            measured[side] = {"pose": pose, "gripper": grip}
        reply = self.bridge.session(self.owner, "start", label=self.label)
        session = (reply.get("state") or {}).get("session") or {}
        if not session.get("id") or session.get("owner") != self.owner or session.get("state") != "active":
            raise RobotError(0, "Backend did not confirm the requested session")
        self.session_id = session["id"]
        state = reply["state"]
        with self.cond:
            self.commanded, self.measured = commanded, measured
            self.measured_observed_at = state.get("observed_at")
            self.latest_state, self.latest_state_at = state, time.monotonic()
            self.started_at = time.time()
            self.last_agent_at = time.monotonic()
            self.state = "running"
        try:
            self._start_server()
            for name, target in (("heartbeat", self._heartbeat_loop), ("streamer", self._stream_loop),
                                 ("monitor", self._monitor_loop), ("observer", self._observer_loop),
                                 ("supervisor", self._supervisor)):
                thread = threading.Thread(target=self._guard, args=(name, target), daemon=True,
                                          name=f"cohere-{name}-{self.robot}")
                self._threads[name] = thread
                thread.start()
            self._capture("session start")
        except BaseException as error:
            self.request_end(f"start failed: {error}", kind="agent")
            self.wait(15.0)
            raise
        log(f"running: {self.robot}, session {self.session_id}")
        return self.status()

    def _preflight(self, state):
        contract = state.get("contract") or {}
        if state.get("protocol") != 2:
            raise RobotError(0, "The backend must support owner-locked sessions")
        if not state.get("connected"):
            raise RobotError(0, "device is not connected")
        if state.get("phase") in BUSY_PHASES or state.get("busy"):
            raise RobotError(0, f"device is busy (phase {state.get('phase')}): {state.get('message')}")
        if contract.get("motion_enabled") is not True:
            raise RobotError(0, f"device is observe-only: {contract.get('motion_blocker')}")
        session = state.get("session") if isinstance(state.get("session"), dict) else {}
        if session.get("state") == "active" and session.get("owner") != self.owner:
            raise RobotError(0, f"an agent session of another owner is active ({session.get('label')}, owner "
                                f"{session.get('owner')})")

    def _guard(self, name, target):
        try:
            target()
        except Exception as error:                       # a thread bug must end the session, not hang it
            log(f"{name} thread crashed: {error}\n{traceback.format_exc()}")
            self.request_end(f"internal error in {name}: {type(error).__name__}: {error}", kind="error")

    def request_end(self, reason, kind="agent", **details):
        """Begin ending the session (once).  kind: "agent" (we end it: /session end + /stop), "device" (the
        device ended it or someone took over: send nothing), "error" (bridge lost: try /session end + /stop)."""
        with self.cond:
            if self.ended is not None:
                return False
            self.ended = {"reason": reason, "kind": kind, "at": time.time(), **details}
            if self.state in ("new", "running"):
                self.state = "ending"
            self.done = True
            self._abort_actions("session ended: " + reason)
            self.cond.notify_all()
        log(f"ending ({kind}): {reason}")
        self._end_requested.set()
        self._wake_monitor.set()
        if "supervisor" not in self._threads:            # failed before the threads started
            self._threads["supervisor"] = threading.Thread(target=self._supervisor, daemon=True)
            self._threads["supervisor"].start()
        return True

    def _supervisor(self):
        self._end_requested.wait()
        with self.cond:
            kind = self.ended["kind"]
        self._stopping.set()
        self._wake_monitor.set()                         # wake sleeping workers so they see _stopping
        self._snapshot_now.set()
        with self.cond:
            self.cond.notify_all()
        for name in ("streamer", "monitor", "observer"):
            thread = self._threads.get(name)
            if thread is not None and thread is not threading.current_thread():
                thread.join(self.timeout + 2.0)
        result = {}
        if self.bridge is not None and kind in ("agent", "error"):
            if self.session_id:
                try:
                    require_ack(self.bridge.session(self.owner, "end"), "/session end")
                    result["session_end_sent"] = True
                except RobotError as error:
                    result["session_end_sent"], result["session_end_error"] = False, str(error)
            try:
                ack = self.bridge.request("POST", "/stop", {"owner": self.owner, "command_seq": self._next_seq()},
                                          timeout=5.0)
                require_ack(ack, "/stop")
                result["stop_sent"] = True
            except RobotError as error:
                result["stop_sent"], result["stop_error"] = False, str(error)
        if self.bridge is not None:
            try:
                state = self.bridge.request("GET", "/state", timeout=3.0)
                require_ack(state, "/state")
                session = state.get("session")
                if "session" in state and session is None:
                    result["device_session"] = None
                elif isinstance(session, dict) and session.get("id") == self.session_id:
                    result["device_session"] = {k: session.get(k) for k in ("state", "reason", "targets")}
                else:
                    result["device_state_error"] = "missing or mismatched session in /state"
            except RobotError as error:
                result["device_state_error"] = str(error)
        heartbeat = self._threads.get("heartbeat")
        if heartbeat is not None:
            heartbeat.join(self.timeout + 2.0)
        with self._station_lock:
            self._ik = None
        with self.cond:
            self.ended.update(result, ended_at=time.time())
            self.state = "ended"
            self.cond.notify_all()
        log(f"ended: {self.ended}")
        self._ended.set()
        if self.server is not None:
            time.sleep(self.linger_s)                    # let waiting API calls see the final states
            self.server.shutdown()
            self.server.server_close()
        self._finished.set()

    # -- device transport ------------------------------------------------------------------------------------
    def _next_seq(self):
        with self.cond:
            self._command_seq = max(self._command_seq + 1, command_seq())
            return self._command_seq

    def _ours(self, command_id):
        if not isinstance(command_id, str):
            return False
        prefix, _, number = command_id.rpartition("-")
        return number.isdigit() and prefix in self.action_ids

    def _heartbeat_loop(self):
        while True:
            try:
                self.bridge.heartbeat(self.owner)
                with self.cond:
                    self.heartbeats_ok += 1
            except RobotError:
                with self.cond:
                    self.heartbeats_failed += 1          # keep beating: a relay stall is not the agent going away
            if self._end_requested.wait(self.heartbeat_s):
                return

    # -- state processing (monitor polls, /target replies, snapshots) ----------------------------------------
    def _process_state(self, state, source):
        if not isinstance(state, dict):
            return
        end = None
        with self.cond:
            self.latest_state, self.latest_state_at = state, time.monotonic()
            measured = {}
            for side in SIDES:
                try:
                    pose, grip = state_tcp(state, side)
                    measured[side] = {"pose": pose, "gripper": grip}
                except (KeyError, TypeError, ValueError):
                    pass
            if len(measured) == len(SIDES):
                self.measured, self.measured_observed_at = measured, state.get("observed_at")
                if self.reset_phase == "resync" and state.get("phase") != "resetting" and not state.get("busy"):
                    if all(m["gripper"] is not None for m in measured.values()):
                        self._resync()
            if self.state != "running":
                return
            if not state.get("connected"):
                end = (f"device disconnected: {state.get('message')}", "device", {})
            else:
                session = state.get("session") if isinstance(state.get("session"), dict) else None
                if session is None or session.get("id") != self.session_id:
                    end = ("device session replaced" + (f" by owner {session.get('owner')} ({session.get('state')})"
                                                        if session else " (no session on the device)"),
                           "device", {"device_session": session})
                elif session.get("state") != "active":
                    end = (f"device ended the session: {session.get('state')}"
                           + (f" ({session.get('reason')})" if session.get("reason") else ""), "device",
                           {"device_session_state": session.get("state"), "device_reason": session.get("reason")})
            if end is None:
                self._check_rejections(state)
                self._check_guard(state)
        if end is not None:
            self.request_end(end[0], kind=end[1], **end[2])

    def _check_rejections(self, state):                  # caller holds the lock
        for side, entry in (state.get("last_target") or {}).items():
            if not isinstance(entry, dict) or entry.get("status") != "rejected":
                continue
            cid = entry.get("command_id")
            if not self._ours(cid) or (side, cid) in self.rejections_seen:
                continue
            self.rejections_seen.add((side, cid))
            action_id = cid.rpartition("-")[0]
            action = self.actions.get(action_id)
            code = rejection_code(entry.get("code"))
            why = entry.get("message") or code
            hold = code not in GUARD_STATES.values()
            message = f"device rejected {side} target {cid} ({entry.get('code') or 'no code'}): {why}"
            self.last_error = message
            log(message)
            if action is not None and action.state not in TERMINAL:
                action.state, action.error, action.finished_at = "failed", message, time.time()
                action.error_code = code
            self._abort_actions(f"an earlier target was rejected ({cid}): {why}", code)
            if not action_id.startswith("hold"):
                self._hold(side, send=hold)
            self.cond.notify_all()

    def _check_guard(self, state):                       # caller holds the lock
        """Abort on contact or oscillation. The backend owns the protective hold."""
        for side, entry in (state.get("guard") or {}).items():
            code = GUARD_STATES.get(entry.get("state")) if isinstance(entry, dict) else None
            if code is None:
                continue
            key = (side, entry.get("state"), entry.get("since"))
            if key in self.guard_seen:
                continue
            self.guard_seen.add(key)
            message = f"{entry['state']} guard: backend stopped the {side} arm at joint {entry.get('joint')}"
            self.last_error = message
            log(message)
            affected = [a for a in self.actions.values() if a.state in ("queued", "executing") and side in a.arms]
            if affected:
                for action in affected:
                    if action.state == "executing":
                        action.state, action.error, action.finished_at = "failed", message, time.time()
                        action.error_code = code
                self._abort_actions(message, code)
            if affected or code == "CONTACT":
                self._hold(side, send=False)
                self.cond.notify_all()

    def _hold(self, side, send=True):       # caller holds the lock
        """After a rejected target the device keeps tracking an earlier frame, so the last *sent* target is not where
        the arm goes.  Send the measured TCP as a hold target and make it the start of the next action: the arm
        stops where it is and no relative move builds on the rejected pose.  ``send`` False (an arm a device guard
        holds): update the start of the next action without sending another target."""
        measured = (self.measured or {}).get(side)
        if measured is None or self.commanded is None:
            return
        self.commanded[side] = Target.from_pose(measured["pose"], self.commanded[side].grip)
        if not send:
            return
        self.hold_counter += 1
        hold_id = f"hold{self.hold_counter}"
        self.action_ids.add(hold_id)
        targets = {s: t.copy() for s, t in self.commanded.items()}
        self.queue.appendleft(Frame(hold_id, self.limits.default_hz, targets, (side,), (), 0))
        log(f"{side} arm held at the measured TCP ({hold_id})")

    # -- monitor: /state poll, settle checks, idle dead-man --------------------------------------------------
    def _monitor_loop(self):
        last_ok = time.monotonic()
        while not self._stopping.is_set():
            with self.cond:
                settling = any(a.state == "executing" and a.settle_started is not None for a in self.actions.values())
            interval = 0.1 if settling else 1.0 / self.state_hz
            self._wake_monitor.wait(interval)
            self._wake_monitor.clear()
            if self._stopping.is_set():
                return
            try:
                state = self.bridge.state()
                last_ok = time.monotonic()
                self._process_state(state, "monitor")
            except RobotError as error:
                if time.monotonic() - last_ok > self.bridge_grace_s:
                    self.request_end(f"bridge/device unreachable for {time.monotonic() - last_ok:.0f} s: "
                                     f"{error.message}", kind="error")
                    return
            self._settle_checks()
            with self.cond:
                idle = time.monotonic() - (self.last_agent_at or time.monotonic())
                running = self.state == "running"
            if running and self.idle_timeout and idle > self.idle_timeout:
                self.request_end(f"agent idle for {idle:.0f} s (> {self.idle_timeout:g} s)", kind="agent")
                return

    def _settle_checks(self):
        completions = []
        with self.cond:
            now = time.monotonic()
            limits = self.limits
            for action in self.actions.values():
                if action.state != "executing" or action.settle_started is None:
                    continue
                if not action.arms:
                    completions.append((action, True, None, None))
                    continue
                fresh = (self.measured is not None and (action.last_device_time is None
                                                        or self.measured_observed_at is None
                                                        or self.measured_observed_at >= action.last_device_time))
                # Settled = two consecutive distinct fresh measurements: TCP within tolerance and moved < 1 mm between
                # them (the measured TCP lags and refreshes slowly; one sample can catch the arm on its way); each
                # commanded gripper within tolerance, or stalled (moved < 0.01 for GRIP_STALL_S after moving toward
                # the target: a grasp closing on an object; the device may report one gripper value twice).  An arm
                # given only a gripper (no pose: a gripper action) is judged by its gripper alone -- its TCP may sag
                # slightly when the gripper closes.
                errors, ok = {}, fresh
                key = self.measured_observed_at if self.measured_observed_at is not None else self.latest_state_at
                previous = action.settle_previous
                distinct = fresh and previous is not None and previous[0] != key
                ok = ok and distinct
                if self.measured is not None:
                    for side in action.arms:
                        m = self.measured[side]
                        commanded_grip = side in action.grippers
                        linear, angular, grip = residual(action.final[side], m["pose"],
                                                         m["gripper"] if commanded_grip else None)
                        stalled = False
                        if grip is not None and grip > limits.settle_gripper and distinct \
                                and previous[2].get(side) is not None:
                            start = action.grip_start.get(side)
                            target = action.final[side].grip
                            still = action.grip_still.get(side)
                            if still is None or abs(m["gripper"] - still[0]) >= 0.01:
                                still = action.grip_still[side] = (m["gripper"], now)
                            stalled = (now - still[1] >= GRIP_STALL_S and start is not None
                                       and abs(m["gripper"] - target) < abs(start - target) - 0.01)
                        posed = side in action.posed
                        errors[side] = ({"position_mm": round(linear * 1000, 2), "rotation_deg": round(angular, 2)}
                                        if posed else {})
                        errors[side]["gripper"] = None if grip is None else round(grip, 3)
                        if commanded_grip:
                            errors[side]["gripper_stalled"] = stalled
                        ok = ok and (not posed or linear <= limits.settle_m and angular <= limits.settle_deg
                                     and math.dist(previous[1][side][:3], m["pose"][:3]) < 0.001) \
                            and (not commanded_grip or grip is not None and (grip <= limits.settle_gripper or stalled))
                    if fresh and (previous is None or previous[0] != key):
                        action.settle_previous = (key, {s: self.measured[s]["pose"] for s in action.arms},
                                                  {s: self.measured[s]["gripper"] for s in action.arms})
                if ok:
                    completions.append((action, True, None, errors))
                elif now - action.settle_started >= limits.settle_timeout_s:
                    completions.append((action, False, f"not settled within {limits.settle_timeout_s:g} s "
                                                       "(measured TCP/gripper still off the final target)", errors))
        for action, settled, note, errors in completions:
            try:
                seq = self._capture(f"completion {action.id}")
            except RobotError as error:
                with self.cond:
                    seq = self.ring[-1]["seq"] if self.ring else None
                note = (note + "; " if note else "") + f"completion snapshot failed: {error.message}"
            with self.cond:
                if action.state != "executing":
                    continue
                action.state, action.finished_at, action.completion_obs_seq = "completed", time.time(), seq
                action.settled, action.note, action.residual = settled, note, errors
                if action.until_contact and not settled and self.last_sent_action == action.id:
                    for side in action.arms:            # blocked short of its target: the commanded pose lies inside
                        self._hold(side, send=False)    # the obstacle, the next action starts from the measured TCP
                stalls = [e.get("gripper_stalled") for e in (errors or {}).values() if "gripper_stalled" in e]
                action.gripper_stalled = any(stalls) if stalls else None
                self.cond.notify_all()
            log(f"action {action.id} completed (settled {settled}) obs {seq}" + (f": {note}" if note else ""))

    # -- streamer: one POST /target per frame on schedule ----------------------------------------------------
    def _stream_loop(self):
        next_due = None
        held = None                       # (frame, monotonic time) the catch-up gate first held that frame
        while not self._stopping.is_set():
            with self.cond:
                if not self.queue:
                    next_due = None
                    self.cond.wait(0.2)
                    continue
                now = time.monotonic()
                if next_due is None:
                    next_due = now
                if next_due - now > 0:
                    self.cond.wait(min(next_due - now, 0.2))
                    continue
                frame = self.queue.popleft()
                generation = self.generation
                before = {side: self.commanded[side] for side in frame.arms}   # (a hold replaces these)
                action = self.actions.get(frame.action_id)
                if action is not None and action.state == "queued":
                    action.state, action.started_at = "executing", time.time()
                    if self.measured is not None:
                        action.grip_start = {side: self.measured[side]["gripper"] for side in action.grippers}
                period = 1.0 / frame.hz
            if action is not None and frame.arms:
                # a contact probe's targets go deeper while the contact guard holds the arm: its gap grows by design
                expected = None if action.until_contact else frame.joints
                lag = self._tracking_lag(frame.arms, expected)
                if lag is not None and lag > (MAX_TRACKING_LAG_RAD if expected is None else MAX_TARGET_GAP_RAD):
                    now = time.monotonic()
                    if held is None or held[0] is not frame:
                        held = (frame, now)
                    if now - held[1] <= MAX_LAG_HOLD_S:
                        with self.cond:
                            if generation == self.generation:      # else cancelled meanwhile: drop it
                                self.queue.appendleft(frame)       # wait at the head for the arm to catch up
                                self.cond.wait(0.05)
                        next_due = None                            # then go on at the frame rate, no burst
                        continue
                    with self.cond:
                        if generation != self.generation:
                            continue
                        self.request_end(f"Joint feedback lag {lag:.2f} rad after {MAX_LAG_HOLD_S:g} s",
                                         kind="error")
                    return
            state = None
            if frame.arms:
                body = self._target_body(frame, generation)
                if body is None:
                    continue
                try:
                    reply = self.bridge.target(body)
                except RobotError as error:
                    if self._target_failed(error, body["command_id"], action, generation):
                        return
                    continue
                state = reply.get("state") if isinstance(reply, dict) else None
            self._record_frame(frame, action, before, state.get("server_time") if isinstance(state, dict) else None)
            if isinstance(state, dict):
                self._process_state(state, "target")
            next_due = max(next_due + period, time.monotonic() - period)   # keep cadence, never burst

    def _target_body(self, frame, generation):
        """Build one frame unless it was cancelled while checking feedback."""
        body = {"owner": self.owner, "command_seq": self._next_seq(),
                "command_id": f"{frame.action_id}-{frame.index + 1}", "mode": "eef",
                "arms": {}}
        with self.cond:
            if generation != self.generation:
                return None
            for side in frame.arms:
                arm = {"pose": frame.targets[side].wire_pose()}
                # A gripper the agent never commanded is left alone: re-sending the measured opening
                # would loosen a grasp (a held object keeps the measured value above the command).
                if side in frame.grippers or self.gripper_commanded[side]:
                    arm["gripper"] = round(frame.targets[side].grip, 4)
                body["arms"][side] = arm
        return body

    def _target_failed(self, error, command_id, action, generation):
        """End streaming on a refusal or transport failure unless the frame was already cancelled."""
        if error.status == 409:
            try:        # record the device's own session state/reason when it explains the 409
                self._process_state(self.bridge.request("GET", "/state", timeout=3.0), "409")
            except RobotError:
                pass
            self.request_end(f"device refused /target: {error.message}", kind="device",
                             target_error=error.message)
            with self.cond:
                self.last_error = f"/target {command_id} refused: {error.message}"
                self.ended.setdefault("target_error", error.message)
            return True
        with self.cond:
            self.targets_failed += 1
            self.last_error = f"/target {command_id} failed: {error}"
            if generation != self.generation:
                return False
            if action is not None and action.state not in TERMINAL:
                action.frames_dropped += 1
                action.state, action.finished_at = "failed", time.time()
                action.error, action.error_code = self.last_error, "DAEMON_ERROR"
            self.request_end(self.last_error, kind="error")
        return True

    def _record_frame(self, frame, action, before, device_time):
        with self.cond:
            for side in frame.arms:
                # A hold (a refusal of this or an earlier frame, a device guard, a stopped contact probe)
                # set while this frame was in flight is where the next action starts: never this frame's
                # target over it.  A plain cancel holds nothing: the device tracks this frame.
                if self.commanded[side] is before[side]:
                    self.commanded[side] = frame.targets[side].copy()
                if side in frame.grippers:
                    self.gripper_commanded[side] = True
            if frame.arms:
                self.targets_sent += 1
            self.last_sent_action = frame.action_id
            if action is not None and action.state == "executing":
                action.frames_sent += 1
                if frame.index == action.frames_total - 1:
                    action.all_sent_at = time.time()
                    action.settle_started = time.monotonic()
                    action.last_device_time = device_time
                    self._wake_monitor.set()
            self.cond.notify_all()

    def _tracking_lag(self, arms, expected=None):
        """Largest |``expected`` ({side: joints}: a frame's) or else the joints the device tracks - measured joints|
        (rad) of ``arms`` in the latest /state; None when /state lacks them (or, for the tracked ones, the device is
        not tracking)."""
        with self.cond:
            state = self.latest_state
        if not state or (expected is None and not state.get("tracking")):
            return None
        reference, measured = expected or state_joints(state, True), state_joints(state, False)
        if reference is None or measured is None:
            return None
        return max(abs(a - b) for side in arms for a, b in zip(reference[side], measured[side]))

    # -- observations ----------------------------------------------------------------------------------------
    def _observer_loop(self):
        while not self._stopping.is_set():
            self._snapshot_now.wait(1.0 / self.obs_hz)
            self._snapshot_now.clear()
            if self._stopping.is_set():
                return
            try:
                self._capture("periodic")
            except RobotError as error:
                with self.cond:
                    self.last_error = f"snapshot failed: {error}"

    def _capture(self, reason, depth=(), full=()):
        """One snapshot: GET /state + GET /preview -> ring record (depth is fetched on demand, never at 2 Hz).
        ``depth`` (cameras): ``/preview?depth=`` -- a device with frame ids adds those cameras' depth PNGs of the same
        frames as the JPEGs (``record["sent_depth"]``).  ``full`` (cameras):
        ``/preview?full=`` -- a device capturing above 640x480 adds those frames' full-resolution JPEGs
        (``record["full"]``; ``camera_meta[cam]["full"]`` = /state's {size, crop} of the regular frame in it)."""
        with self._capture_lock:
            # An action can start and finish while the depth PNG is in flight.
            # Only an idle arm whose epoch stays unchanged can use this pose.
            if depth:
                with self.cond:
                    idle = {} if self.reset_phase else self._motion_epoch.copy()
                    for action in self.actions.values():
                        if action.state in ("queued", "executing"):
                            for side in action.arms:
                                idle.pop(side, None)
            state = self.bridge.state()
            images, image_error, sent_depth, sent_full = {}, None, {}, {}
            query = "&".join(f"{key}={','.join(cams)}" for key, cams in (("depth", depth), ("full", full)) if cams)
            path = "/preview" + ("?" + query if query else "")
            try:
                images = parse_preview(self.bridge.request("GET", path, timeout=5.0, raw=True), sent_depth, sent_full)
                if not images:
                    image_error = "device returned no camera frames (cameras off?)"
            except (RobotError, ValueError) as error:
                image_error = f"/preview failed: {error}"
            live_cams = (state.get("cameras") or {}).get("live") or {}
            camera_meta = {}
            for cam in CAMERAS:
                meta = live_cams.get(cam) if isinstance(live_cams, dict) else None
                if isinstance(meta, dict):
                    camera_meta[cam] = {"has_depth": bool(meta.get("has_depth")), "intrinsics": meta.get("intrinsics"),
                                        "serial": meta.get("serial"), "captured_at": meta.get("captured_at"),
                                        "depth_captured_at": meta.get("depth_captured_at"), "full": meta.get("full")}
            self._process_state(state, "snapshot")
            native = state.get("state") or {}
            arms = {}
            for side in SIDES:
                try:
                    pose, grip = state_tcp(state, side)
                except (KeyError, TypeError, ValueError):
                    pose, grip = None, None
                joints = native.get(side + "_arm_joint_state")
                ee_pose = native.get(side + "_ee_pose")
                arms[side] = {"pose": None if pose is None else [round(v, 6) for v in pose],
                              "gripper": None if grip is None else round(grip, 4),
                              "joints": [round(float(v), 5) for v in joints] if isinstance(joints, list) else None,
                              "ee_pose": [round(float(v), 6) for v in ee_pose] if isinstance(ee_pose, list) else None}
            server_time, observed_at = state.get("server_time"), state.get("observed_at")
            record = {"seq": 0, "time": time.time(), "monotonic": time.monotonic(), "reason": reason,
                      "arms": arms, "state": native, "jpeg": images, "image_error": image_error, "paths": {},
                      "depth": {}, "depth_paths": {}, "depth_error": None, "observed_at": observed_at,
                      "full": sent_full, "full_paths": {},
                      "sent_depth": sent_depth,
                      "camera_meta": camera_meta,
                      "state_age_s": (round(server_time - observed_at, 3)
                                      if isinstance(server_time, (int, float)) and isinstance(observed_at, (int, float))
                                      else None),
                      "device": {"phase": state.get("phase"), "tracking": bool(state.get("tracking")),
                                 "message": state.get("message")}}
            with self.cond:
                if depth:
                    record["idle_epochs"] = idle
                self.seq += 1
                record["seq"] = self.seq
                record["commanded"] = {s: t.as_dict() for s, t in self.commanded.items()}
                self.ring.append(record)
                self.cond.notify_all()
            return record["seq"]

    def _image_paths(self, record):
        """Write a served snapshot's JPEGs under obs_dir once; -> {camera: path}."""
        return self._write_files(record, "jpeg", "paths", ".jpg")

    def _depth_paths(self, record):
        """Write a served snapshot's 16-bit depth PNGs under obs_dir once; -> {camera: path}."""
        return self._write_files(record, "depth", "depth_paths", "_depth.png")

    def _write_files(self, record, data_key, paths_key, suffix):
        """Write ``record[data_key]`` ({camera: bytes}) under obs_dir once, as ``<session>-<seq>_<camera><suffix>``
        (paths kept in ``record[paths_key]``); -> {camera: path}."""
        wrote = False
        for camera, data in (record.get(data_key) or {}).items():
            if camera in record[paths_key] and Path(record[paths_key][camera]).is_file():
                continue
            self.obs_dir.mkdir(parents=True, exist_ok=True)
            path = self.obs_dir / f"{self.session_id[:8]}-{record['seq']:06d}_{camera}{suffix}"
            tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
            record[paths_key][camera] = str(path)
            wrote = True
        if wrote:
            self._prune_obs_dir()
        return dict(record[paths_key])

    def _prune_obs_dir(self):
        """Keep the JPEGs and depth PNGs of the newest ``obs_keep`` snapshots in obs_dir (any session)."""
        with self._prune_lock:
            groups = {}
            try:
                for path in (*self.obs_dir.glob("*.jpg"), *self.obs_dir.glob("*_depth.png")):
                    try:
                        mtime = path.stat().st_mtime
                    except OSError:
                        continue
                    stem = path.name.rsplit("_cam", 1)[0]
                    groups.setdefault(stem, [0.0, []])
                    groups[stem][0] = max(groups[stem][0], mtime)
                    groups[stem][1].append(path)
            except OSError:
                return
            for _, paths in sorted(groups.values(), key=lambda g: g[0])[:max(0, len(groups) - self.obs_keep)]:
                for path in paths:
                    try:
                        path.unlink()
                    except OSError:
                        pass

    def _obs_payload(self, record):
        images = self._image_paths(record)
        depths = self._depth_paths(record)
        full = self._write_files(record, "full", "full_paths", "_full.jpg") if record.get("full") else {}
        with self.cond:
            return {"ok": True, "seq": record["seq"], "session": self.session_id, "time": record["time"],
                    "age_s": round(time.monotonic() - record["monotonic"], 3), "reason": record["reason"],
                    "instruction": self.instruction, "frame": "tcp, each arm's base frame",
                    "arms": record["arms"], "state": record["state"], "state_age_s": record["state_age_s"],
                    "device": record["device"], "cameras": list(record["jpeg"]), "images": images,
                    "image_urls": {c: f"/obs/{record['seq']}/{c}.jpg" for c in record["jpeg"]},
                    "image_error": record["image_error"],
                    "depths": depths,
                    "depth_urls": {c: f"/obs/{record['seq']}/{c}_depth.png" for c in (record.get("depth") or {})},
                    "depth_error": record.get("depth_error"),
                    "full": full,
                    "camera_meta": record.get("camera_meta") or {},
                    "commanded": record["commanded"],
                    "commanded_now": {s: t.as_dict() for s, t in self.commanded.items()},
                    "queue_frames": len(self.queue), "active": self.state == "running"}

    # -- agent API -------------------------------------------------------------------------------------------
    def _start_server(self):
        daemon = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _send(self, status, body, content_type="application/json"):
                if not isinstance(body, (bytes, bytearray)):
                    body = json.dumps(body, ensure_ascii=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _handle(self, method):
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    if length < 0 or length > MAX_BODY_BYTES:
                        raise RequestError(413, "request body too large")
                    raw = self.rfile.read(length) if length else b""
                    if not hmac.compare_digest(self.headers.get("Authorization", "").encode(),
                                               ("Bearer " + daemon._token).encode()):
                        self._send(403, {"ok": False, "error": "Unauthorized"})
                        return
                    if self.headers.get(MONITOR_HEADER, "").lower() != "monitor":
                        with daemon.cond:
                            daemon.last_agent_at = time.monotonic()
                    status, body, content_type = daemon.route_request(method, self.path, raw)
                    self._send(status, body, content_type)
                except RequestError as error:
                    body = {"ok": False, "error": error.message}
                    if error.code:
                        body["code"] = error.code
                    if error.detail:
                        body["detail"] = error.detail
                    self._send(error.status, body)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as error:      # never kill the server thread; report readable errors
                    try:
                        self._send(500, {"ok": False, "error": f"{type(error).__name__}: {error}"})
                    except OSError:
                        pass

            def do_GET(self):
                self._handle("GET")

            def do_POST(self):
                self._handle("POST")

        class Server(ThreadingHTTPServer):
            daemon_threads = True

        self.server = Server(("127.0.0.1", self.api_port), Handler)
        self.api_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        thread = threading.Thread(target=self.server.serve_forever, daemon=True, name=f"cohere-api-{self.robot}")
        self._threads["api"] = thread
        thread.start()

    def route_request(self, method, path, raw):
        parts = urlsplit(path)
        query = {k: v[-1] for k, v in parse_qs(parts.query).items()}
        segments = [s for s in parts.path.split("/") if s]
        if method == "GET":
            if segments == ["status"]:
                return 200, self.status(), "application/json"
            if segments == ["obs"]:
                want_depth = query.get("depth") in ("1", "true", "True")
                return 200, self.wait_obs(query.get("after"), query.get("wait"), depth=want_depth,
                                          cameras=query.get("cameras"), full=query.get("full")), "application/json"
            if len(segments) == 2 and segments[0] == "obs":
                return 200, self._obs_payload(self._find(segments[1])), "application/json"
            if len(segments) == 3 and segments[0] == "obs" and segments[2].endswith(".jpg"):
                return 200, self.jpeg(segments[1], segments[2][:-4]), "image/jpeg"
            if len(segments) == 3 and segments[0] == "obs" and segments[2].endswith("_depth.png"):
                return 200, self.depth_png(segments[1], segments[2][:-10]), "image/png"
            if len(segments) == 2 and segments[0] == "depth":
                return 200, self.observe_depth(segments[1]), "application/json"
            if len(segments) == 3 and segments[0] == "camera" and segments[1] == "depth":
                return 200, self.live_depth_png(segments[2]), "image/png"
            if len(segments) == 2 and segments[0] == "action":
                return 200, self.action_status(segments[1], query.get("wait")), "application/json"
            raise RequestError(404, f"unknown endpoint GET {parts.path}")
        if method == "POST":
            body = self._json(raw)
            if segments == ["audio"]:
                with self.cond:
                    if self.state != "running":
                        raise RequestError(409, "session is not active", "SESSION_ENDED")
                return 200, audio.listen(self.robot, self.bridge, body), "application/json"
            if segments == ["action"]:
                return 200, self.submit(body), "application/json"
            if segments == ["cancel"]:
                return 200, self.cancel(), "application/json"
            if segments == ["reset"]:
                return 200, self.reset_arms(body), "application/json"
            if segments == ["done"]:
                return 200, self.mark_done(bool(body.get("drain", False))), "application/json"
            if segments == ["end"]:
                return 200, self.end(body), "application/json"
            raise RequestError(404, f"unknown endpoint POST {parts.path}")
        raise RequestError(405, "method not allowed")

    @staticmethod
    def _json(raw):
        if not raw:
            return {}
        try:
            body = json.loads(raw)
        except ValueError as error:
            raise RequestError(400, f"invalid JSON: {error}") from None
        if not isinstance(body, dict):
            raise RequestError(400, "request body must be a JSON object")
        return body

    def _current_action(self):
        for action in reversed(self.actions.values()):
            if action.state == "executing":
                return action
        for action in self.actions.values():
            if action.state == "queued":
                return action
        return next(reversed(self.actions.values()), None) if self.actions else None

    @property
    def last_error(self):
        return self._last_error

    @last_error.setter
    def last_error(self, text):
        """The latest error keeps its time: /status gives its age, since it stays until the next error replaces it."""
        self._last_error, self.last_error_at = text, (time.monotonic() if text else None)

    def status(self):
        with self.cond:
            now = time.monotonic()
            latest = self.ring[-1] if self.ring else None
            current = self._current_action()
            device = device_summary(self.latest_state) if self.latest_state else None
            if device is not None:
                device["polled_age_s"] = round(now - self.latest_state_at, 3)
            return {
                "ok": True, "active": self.state == "running", "state": self.state, "robot": self.robot,
                "owner": self.owner, "session": self.session_id, "protocol": 2,
                "label": self.label, "instruction": self.instruction,
                "bridge_url": self.default_bridge_url, "api_url": self.api_url,
                "pid": os.getpid(), "started_at": self.started_at,
                "latest_obs_seq": latest["seq"] if latest else None,
                "latest_obs_age_s": round(now - latest["monotonic"], 3) if latest else None,
                "obs_buffered": len(self.ring), "queue_frames": len(self.queue),
                "queue_seconds": round(sum(1.0 / f.hz for f in self.queue), 3),
                "current_action": current.as_dict() if current else None,
                "done": self.done, "done_after_queue": self.done_after_queue, "reset": self.reset_phase,
                "last_error": self.last_error,
                "last_error_age_s": None if self.last_error_at is None else round(now - self.last_error_at, 1),
                "commanded": {s: t.as_dict() for s, t in self.commanded.items()} if self.commanded else None,
                "gripper_commanded": dict(self.gripper_commanded),
                "measured": ({s: {"pose": [round(v, 6) for v in m["pose"]],
                                  "gripper": None if m["gripper"] is None else round(m["gripper"], 4)}
                              for s, m in self.measured.items()} if self.measured else None),
                "device": device, "targets_sent": self.targets_sent, "targets_failed": self.targets_failed,
                "heartbeats_ok": self.heartbeats_ok, "heartbeats_failed": self.heartbeats_failed,
                "agent_idle_s": None if self.last_agent_at is None else round(now - self.last_agent_at, 3),
                "idle_timeout_s": self.idle_timeout, "limits": self.limits.as_dict(),
                "ended": dict(self.ended) if self.ended else None,
            }

    def _find(self, seq_text):
        with self.cond:
            if seq_text == "latest":
                if not self.ring:
                    raise RequestError(404, "no observation yet")
                return self.ring[-1]
            try:
                seq = int(seq_text)
            except ValueError:
                raise RequestError(400, "obs seq must be an integer or 'latest'") from None
            for record in self.ring:
                if record["seq"] == seq:
                    return record
        raise RequestError(404, f"observation {seq} is not in the ring buffer (keeps the last {self.ring.maxlen})")

    def _fetch_validated_depth(self, camera):
        """Fetch and validate a 16-bit grayscale depth PNG from the device bridge on demand."""
        if camera not in CAMERAS:
            raise RequestError(400, f"unknown camera {camera!r}")
        try:
            png = self.bridge.request("GET", f"/camera/depth/{camera}", timeout=5.0, raw=True)
        except RobotError as error:
            if error.status == 404 or (error.status == 503 and
                                       error.message in ("No depth frame", "Depth frame is stale")):
                raise RequestError(503, f"{camera}: {error.message}", "DEPTH_UNAVAILABLE") from None
            raise RequestError(error.status or 502, f"{camera}: {error.message}", error.code) from None
        return (png, *self._depth_png_size(camera, png), time.time())

    @staticmethod
    def _depth_png_size(camera, png):
        """PNG signature and IHDR -> (width, height). The device encodes one unsigned 16-bit grayscale value per pixel."""
        if len(png) < 33 or png[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
            raise RequestError(502, f"{camera}: expected a depth PNG", "DEPTH_INVALID")
        width, height, bits, color = struct.unpack_from(">IIBB", png, 16)
        if not width or not height or (bits, color) != (16, 0):
            raise RequestError(502, f"{camera}: expected a 16-bit grayscale depth PNG", "DEPTH_INVALID")
        return width, height

    def observe_depth(self, camera):
        """Fetch the device depth PNG and the corresponding projection parameters."""
        png, width, height, received_at = self._fetch_validated_depth(camera)
        with self.cond:
            cameras = (self.latest_state or {}).get("cameras") or {}
            metadata = (cameras.get("live") or {}).get(camera) or {}
        intrinsics = frame_intrinsics(metadata)
        if intrinsics and (intrinsics["width"], intrinsics["height"]) != (width, height):
            intrinsics = None
        return {"ok": True, "camera": camera, "width": width, "height": height, "depth_scale_m": 0.001,
                "invalid_value": 0, "received_at": received_at, "intrinsics": intrinsics,
                "metadata_depth_captured_at": metadata.get("depth_captured_at"),
                "png_base64": base64.b64encode(png).decode("ascii")}

    def wait_obs(self, after, wait, depth=False, cameras=None, full=None):
        """The newest snapshot (seq > ``after``, waiting up to ``wait`` s); ``depth``: then a fresh one with the depth
        of ``cameras`` (``_depth_snapshot``); ``full`` (comma-separated cameras): a fresh one with their
        full-resolution JPEGs (``/preview?full=``; none from a device without them)."""
        try:
            after = None if after in (None, "") else int(after)
            wait = 0.0 if wait in (None, "") else float(wait)
        except ValueError:
            raise RequestError(400, "after must be an integer and wait a number") from None
        if not math.isfinite(wait) or wait < 0:
            raise RequestError(400, "wait must be >= 0")
        cameras = CAMERAS if cameras is None else tuple(c for c in cameras.split(",") if c)
        full = tuple(c for c in (full or "").split(",") if c)
        if set(cameras + full) - set(CAMERAS):
            raise RequestError(400, f"unknown camera(s) {', '.join(sorted(set(cameras + full) - set(CAMERAS)))}")
        deadline = time.monotonic() + min(wait, MAX_OBS_WAIT_S)
        with self.cond:
            while True:
                latest = self.ring[-1] if self.ring else None
                if latest is not None and (after is None or latest["seq"] > after):
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self.state == "ended":
                    return {"ok": True, "timeout": True, "seq": None,
                            "latest_seq": latest["seq"] if latest else None, "active": self.state == "running"}
                self.cond.wait(remaining)
        if depth:
            latest = self._depth_snapshot(cameras, full)
        elif full:
            try:
                latest = self._find(str(self._capture("full", full=full)))
            except RobotError as error:
                raise RequestError(502, f"snapshot failed: {error.message}") from None
        return self._obs_payload(latest)

    def _depth_snapshot(self, cameras, full=()):
        """A fresh snapshot with the depth of ``cameras`` (see DEPTH_SYNC_S).

        A device with frame ids sends the depth PNGs in the snapshot's own /preview bundle, of the same cached frames as
        its JPEGs; a camera it left out is fetched from /camera/depth right
        after. A PNG naming its frame (``depth_frame``) counts only when that frame is the snapshot's JPEG, else the
        whole snapshot is taken once more, then that camera is STALE; a PNG without a frame id is
        held to the /state capture times.
        The record is in the ring (visible to other /obs calls) from its capture on: its depth and depth_error are
        gathered aside and published together under the lock, never a half-filled dict another reader iterates."""
        for _ in range(2):
            started = time.monotonic()
            try:
                record = self._find(str(self._capture("depth", cameras, full)))
            except RobotError as error:
                raise RequestError(502, f"snapshot failed: {error.message}") from None
            with self.cond:
                sent = record.pop("sent_depth", None) or {}
            meta, depths, errors, other_frame = record["camera_meta"], {}, {}, False
            for cam in cameras:
                if not (meta.get(cam) or {}).get("has_depth"):
                    continue
                try:
                    png = sent[cam] if cam in sent else self._fetch_validated_depth(cam)[0]
                    self._depth_png_size(cam, png)
                except RequestError as error:
                    errors[cam] = error.message
                    continue
                lag = time.monotonic() - started
                frame, jpeg = depth_frame(png), record["jpeg"].get(cam)
                stamps = ((record["observed_at"], frame.get("captured_at")) if frame is not None else
                          (record["observed_at"], meta[cam].get("captured_at"), meta[cam].get("depth_captured_at")))
                side = WRIST_ARM.get(cam)
                with self.cond:
                    moving = side is not None and record["idle_epochs"].get(side) != self._motion_epoch[side]
                if frame is not None and (jpeg is None or frame.get("sha256") != hashlib.sha256(jpeg).hexdigest()):
                    other_frame = True
                    errors[cam] = (f"STALE: {cam}: the depth PNG is of another camera frame (captured at "
                                   f"{frame.get('captured_at')}) than the snapshot's RGB, in two snapshots; call it "
                                   "again")
                elif not all(isinstance(t, (int, float)) for t in stamps):
                    errors[cam] = (f"STALE: {cam}: the device gave no capture time for the arm pose, RGB or depth (it "
                                   "cannot tell they belong together); call it again, or use another camera")
                elif max(stamps) - min(stamps) > DEPTH_SYNC_S or lag > DEPTH_FETCH_S:
                    errors[cam] = (f"STALE: {cam}: arm pose, RGB and depth captured {max(stamps) - min(stamps):.2f} s "
                                   f"apart, depth {lag:.2f} s after the snapshot began "
                                   f"(limits {DEPTH_SYNC_S:g} / {DEPTH_FETCH_S:g} s); call it again")
                elif moving:
                    errors[cam] = (f"STALE: {cam}: the {side} arm may have moved during capture; call "
                                   "it again once the arm has stopped (its queue report)")
                else:
                    depths[cam] = png
            if not other_frame:
                break
        with self.cond:
            record["depth"], record["depth_error"] = depths, errors or None
        return record

    def jpeg(self, seq_text, camera):
        record = self._find(seq_text)
        if camera not in record["jpeg"]:
            raise RequestError(404, f"no {camera!r} image in observation {record['seq']}; cameras: "
                                    f"{', '.join(record['jpeg']) or 'none'} ({record['image_error'] or 'ok'})")
        return record["jpeg"][camera]

    def depth_png(self, seq_text, camera):
        record = self._find(seq_text)
        depths = record.get("depth") or {}
        if camera not in depths:
            err = (record.get("depth_error") or {}).get(camera) or "no depth frame"
            raise RequestError(404, f"no {camera!r} depth in observation {record['seq']}; depths: "
                                    f"{', '.join(depths) or 'none'} ({err})")
        return depths[camera]

    def live_depth_png(self, camera):
        png, _, _, _ = self._fetch_validated_depth(camera)
        return png

    def action_status(self, action_id, wait):
        try:
            wait = 0.0 if wait in (None, "") else min(float(wait), MAX_ACTION_WAIT_S)
        except ValueError:
            raise RequestError(400, "wait must be a number") from None
        deadline = time.monotonic() + max(0.0, wait)
        with self.cond:
            while True:
                action = self.actions.get(action_id)
                if action is None:
                    raise RequestError(404, f"unknown action {action_id!r}")
                remaining = deadline - time.monotonic()
                if action.state in TERMINAL or remaining <= 0:
                    result = action.as_dict()
                    result.update(ok=True, queue_frames=len(self.queue),
                                  queue_position_frames=self._frames_ahead(action_id))
                    return result
                self.cond.wait(remaining)

    def _frames_ahead(self, action_id):
        for count, frame in enumerate(self.queue):
            if frame.action_id == action_id:
                return count
        return None

    def _abort_actions(self, reason, code=None):          # caller holds the lock
        """Queued actions -> cancelled; actions with frames already sent -> interrupted (``code``: their error_code)."""
        self.generation += 1
        self.queue.clear()
        self.queue_joints = None
        now = time.time()
        for action in self.actions.values():
            if action.state == "queued":
                action.state, action.error, action.finished_at, action.error_code = "cancelled", reason, now, code
            elif action.state == "executing":
                action.state, action.error, action.finished_at, action.error_code = "interrupted", reason, now, code
                if action.until_contact:            # stopped short: the last sent frame may lie inside the obstacle
                    for side in action.arms:
                        self._hold(side, send=False)

    def cancel(self):
        with self.cond:
            cancelled = [a.id for a in self.actions.values() if a.state == "queued"]
            interrupted = [a.id for a in self.actions.values() if a.state == "executing"]
            frames = len(self.queue)
            self._abort_actions("cancelled by agent")
            self.cond.notify_all()
            return {"ok": True, "dropped_frames": frames, "cancelled": cancelled, "interrupted": interrupted,
                    "note": "queued frames dropped; the robot holds the last target already sent"}

    def mark_done(self, drain):
        with self.cond:
            if self.state != "running":
                raise RequestError(409, f"session is not active ({self.state})")
            dropped = 0
            if not drain:
                dropped = len(self.queue)
                self._abort_actions("task finished by agent")
            self.done, self.done_after_queue = True, bool(drain)
            self.cond.notify_all()
            return {"ok": True, "done": True, "drain": bool(drain), "dropped_frames": dropped}

    def end(self, body):
        """POST /end {drain?, wait_s?, reason?}: /done (drain: let the queue play), then end the session (/session
        end + /stop) and exit.  Replies once the end requests went out."""
        drain = bool(body.get("drain", False))
        wait_s = body.get("wait_s", 20.0)
        reason = body.get("reason") or "finished by agent"
        if isinstance(wait_s, bool) or not isinstance(wait_s, (int, float)) or not 0 <= wait_s <= 600:
            raise RequestError(400, "wait_s must be within 0..600")
        if not isinstance(reason, str) or len(reason) > 200:
            raise RequestError(400, "reason must be a string of at most 200 characters")
        deadline = time.monotonic() + float(wait_s)
        reply = {"drain": drain, "dropped_frames": 0, "drained": None}
        with self.cond:
            if self.state == "running":
                if not drain:
                    reply["dropped_frames"] = len(self.queue)
                self.done, self.done_after_queue = True, drain
                if drain:
                    while self.state == "running" and time.monotonic() < deadline and (
                            self.queue or any(a.state in ("queued", "executing") for a in self.actions.values())):
                        self.cond.wait(min(0.5, max(0.0, deadline - time.monotonic())))
                    reply["drained"] = not self.queue and not any(
                        a.state in ("queued", "executing") for a in self.actions.values())
        self.request_end(reason, kind="agent")
        self._ended.wait(max(5.0, deadline - time.monotonic()) + 10.0)
        with self.cond:
            reply.update(state=self.state, ended=dict(self.ended) if self.ended else None)
        return end_result(reply)

    def _check_submit(self, action_id):                  # caller holds the lock
        if self.state != "running":
            raise RequestError(409, f"session is not active ({self.state}"
                                    + (f": {self.ended['reason']}" if self.ended else "") + ")")
        if self.done:
            raise RequestError(409, "session is marked done (finish_session / POST /done): it takes no more actions")
        if self.reset_phase:
            raise RequestError(409, "a reset is running" + (" (waiting for the device to finish it)"
                                                           if self.reset_phase == "resync" else "")
                               + "; actions are accepted again once it is done")
        if action_id is not None and action_id in self.action_ids:
            raise RequestError(409, f"action id {action_id!r} already used in this session; nothing was queued: "
                                    "send it again under a new id", "DAEMON_ERROR")

    def _check_idle(self):                               # caller holds the lock
        """One action at a time, for both arms (the frames are one stream; two arms move together in one action): a
        submit while another action is not over -- frames pending or its settle check running -- is refused, never
        appended behind it.  ``replace`` aborts the running one first."""
        busy = next((a for a in self.actions.values() if a.state not in TERMINAL), None)
        if busy is not None:
            raise RequestError(409, f"arm busy with {busy.id} until it ends ({busy.state}, arms "
                                    f"{', '.join(busy.arms) or 'none'}): wait for it (GET /action/{busy.id}?wait=), "
                                    "cancel it, or submit with replace", "ARM_BUSY")

    def _check_frames(self, count, hz):                  # caller holds the lock
        limits = self.limits
        if count > limits.max_action_frames:
            raise RequestError(400, f"action needs {count} frames at {hz:g} Hz; limit "
                                    f"{limits.max_action_frames} (split it or lower hz)")
        if len(self.queue) + count > limits.max_queue_frames:
            raise RequestError(409, f"queue would exceed {limits.max_queue_frames} frames; wait or cancel")

    def submit(self, body):
        """Frames under the lock; joint-speed pacing (slow: IK per frame) without it; then queue the frames if the
        queue tail they start from did not change meanwhile (else plan again)."""
        hz, parsed, requested_id, replace = parse_action(body, self.limits)
        limits = action_limits(body, self.limits)          # its speed factor on the caps
        until_contact = bool(body.get("until_contact", False))
        with self.cond:
            self._check_submit(requested_id)
            if until_contact and (self.latest_state.get("contract") or {}).get("contact_guard") is not True:
                raise RequestError(422, "Backend does not advertise contact protection", "GRIPPER_FLOOR")
            if replace:
                self._abort_actions("replaced by a newer action")
            self._check_idle()
        for _ in range(5):
            with self.cond:
                self._check_submit(requested_id)
                action_id = requested_id
                while action_id is None or action_id in self.action_ids:
                    self.action_counter += 1
                    action_id = f"a{self.action_counter}"
                tail_frame, generation = (self.queue[-1] if self.queue else None), self.generation
                base = dict(tail_frame.targets) if tail_frame else dict(self.commanded)
                frames, stretched, duration, arms, grippers = interpolate(action_id, base, parsed, hz, limits)
                self._check_frames(len(frames), hz)
                refuse({side: self.fence.guard(side, [(f.targets[side].pose(), None, None, False) for f in frames],
                                               start_tcp=base[side].pose(), until_contact=until_contact, floor=False)
                        for side in arms})                 # the fence first: no joint prediction needed
                start = self._joint_start(arms)
                has_queue = bool(self.queue)
                grip_cmd = dict(self.gripper_commanded)
                # where the arm is: the floor guard's start (none while the queue runs: it starts at the queue tail)
                measured = None if has_queue or self.latest_state is None else state_joints(self.latest_state, False)
            if start is None:
                raise RequestError(422, "Motion requires current joint feedback", "DAEMON_ERROR")
            floor = None if until_contact else self._floor_starts(start, base, arms, has_queue, grip_cmd, measured)
            planned = len(frames)
            frames, predicted, paced = self._pace(start, base, frames, arms, hz, limits)
            if paced:
                stretched = sorted(stretched + paced, key=lambda entry: entry["waypoint"])
                duration += (len(frames) - planned) / hz
                with self.cond:
                    self._check_frames(len(frames), hz)
            checked, tail, joint_space, replaced = frames, None, [], set()
            gate = self._gate(start, predicted, arms) if predicted is not None else None
            if gate:
                checked, tail, joint_space, replaced = self._station_check(gate, start, base, frames, arms, hz, limits,
                                                                           until_contact, floor)
            if tail is None and predicted is not None:  # not station-simulated: the joints the local prediction expects
                for frame, (joints, missed) in zip(frames, predicted):
                    frame.joints = None if missed else joints
            if floor is not None and predicted is not None:   # the frames that go out, joint-space legs included
                refuse(self._floor_verdicts(base, floor, frames, predicted, arms, grippers) if tail is None else
                       self._floor_verdicts(base, floor, checked, [(f.joints, ()) for f in checked], arms, grippers))
            if checked is not frames:
                duration += (len(checked) - len(frames)) / hz
                frames = checked
                with self.cond:
                    self._check_frames(len(frames), hz)
            with self.cond:
                self._check_submit(requested_id)
                self._check_idle()                         # another submit won the race meanwhile
                # unchanged = no abort since, and the tail frame is still queued or was sent (= commanded now)
                if self.generation != generation or (self.queue and self.queue[-1] is not tail_frame) \
                        or action_id in self.action_ids:
                    continue
                action = Action(action_id, self.session_id, hz, arms, grippers, len(frames), duration, stretched,
                                {side: frames[-1].targets[side].copy() for side in SIDES}, joint_space)
                action.until_contact = until_contact
                action.posed = tuple(s for s in SIDES if any("pos" in (wp.get(s) or {}) for wp in parsed))
                self.actions[action_id] = action
                for side in arms:
                    self._motion_epoch[side] += 1
                self.action_ids.add(action_id)
                while len(self.actions) > ACTION_HISTORY:
                    oldest = next(iter(self.actions))
                    if self.actions[oldest].state not in TERMINAL:
                        break
                    self.actions.pop(oldest)
                ahead = len(self.queue)
                self.queue.extend(frames)
                if arms:                                   # a pure pause keeps the tail joints
                    self.queue_joints = tail if tail is not None else predicted[-1][0] if predicted else None
                self.cond.notify_all()
                return {"ok": True, "id": action_id, "frames": len(frames), "hz": hz, "arms": list(arms),
                        "grippers": list(grippers), "planned_duration_s": round(duration, 3), "stretched": stretched,
                        "joint_space": joint_space, "queued_frames_ahead": ahead,
                        "eta_s": round(sum(1.0 / f.hz for f in self.queue), 3),
                        "final_target": {side: action.final[side].as_dict() for side in SIDES}}
        raise RequestError(409, "the queue kept changing while the action was being checked; retry")

    def _joint_start(self, arms):                        # caller holds the lock
        """Joints + measured grippers the joint prediction (pacing) starts from: the predicted
        queue tail, else the joints the device tracks, else the measured ones; None when nothing moves or /state has
        no joints."""
        if not arms or self.latest_state is None:
            return None
        q = (self.queue_joints if self.queue and self.queue_joints else
             state_joints(self.latest_state, True) or state_joints(self.latest_state, False))
        grips = state_grips(self.latest_state)
        if None in grips.values():
            raise RequestError(422, "Motion requires current gripper feedback", "DAEMON_ERROR")
        return None if q is None else ({side: list(v) for side, v in q.items()}, grips)

    def _floor_starts(self, start, base, arms, has_queue, grip_cmd, measured):
        """Where each moving arm starts, for the floor guard's ESCAPE -> {arm: (joints at its start pose ``base`` or
        None, its gripper opening there)}.  Joints AT the commanded start pose -- the pose the frames are
        interpolated from, so the start and the frames compare to a fraction of a millimetre: the ``measured`` ones
        (None while a queue runs), then the prediction's start (the joints the device tracks / the queue tail), each
        only when the model puts it there within the IK's own tolerance (START_TOL_M), else the model's IK there
        seeded with them, then standard seeds (``FenceGuard.joints_for``; None away from the table).  The measured
        joints sit a few tenths of a millimetre off the commanded pose (enough to make a gripper closing look like a
        dip), and after a contact hold the tracked ones are the device's hold point, backed off the contact (the
        commanded pose is re-synced to the measured one then).  Gripper: the commanded opening once
        the agent commanded it (or a queue runs), else the measured one."""
        out = {}
        for side in arms:
            q = self.fence.joints_for(side, base[side].pose(), *(j[side] for j in (measured, start[0]) if j),
                                      tol_m=fence.START_TOL_M)
            out[side] = (q, base[side].grip if has_queue or grip_cmd[side] else start[1][side])
        return out

    def _floor_verdicts(self, base, floor, frames, predicted, arms, grippers):
        """GRIPPER_FLOOR along a new action's frames as they go out (the fence was checked before; after the station
        check: its frames, joint-space legs included, one chain -- a straight leg after a joint-space one is judged
        from where that leg ends) -> {arm: verdict}.  ``predicted``: per frame ({arm: joints}, the arms whose
        prediction missed).  A frame's joints: the station-simulated ones, else its arm's prediction (per arm: one
        arm's miss does not discard the other's), each only when it fits the frame's TCP (mm); else, near the table,
        the model's IK seeded with them, the frame before and the start, then standard seeds
        (``FenceGuard.joints_for``); a frame still without joints there is refused (the rest of that arm's frames are
        not solved).  ``floor``: ``_floor_starts``.  A frame at the start pose (only its gripper moves) takes the
        start's joints."""
        out = {}
        for side in arms:
            q_start, g_start = floor[side]
            start_tcp = base[side].pose()
            steps = list(zip(frames, predicted))
            path, q_prev = [], q_start
            for frame, (joints, missed) in steps:
                tcp = frame.targets[side].pose()
                q = q_start if q_start is not None and self.fence.still(tcp, start_tcp) else \
                    self.fence.joints_for(side, tcp, (frame.joints or {}).get(side),
                                          None if side in missed else (joints or {}).get(side), seeds=(q_prev, q_start))
                path.append((tcp, q, frame.targets[side].grip if side in grippers else g_start, side in grippers))
                if q is None and self.fence.near_floor(side, tcp):
                    break                                  # refused at this frame
                q_prev = q or q_prev
            out[side] = self.fence.guard(side, path, start_tcp=start_tcp, start_q=q_start, start_grip=g_start,
                                         fence=False, total=len(steps))
        return out

    def _pace(self, start, base, frames, arms, hz, limits=None):
        """Joint-speed pacing of a new action (the device rejects a target > 0.35 rad from the measured joints, and
        near a singular wrist the TCP speed caps alone can need several rad/s): predict the moving arms' joints frame
        by frame (small-step IK from ``start``, first moved onto the ``base`` targets when that converges; an arm the
        action does not move keeps its joints) and split each step whose largest joint change exceeds
        ``max_joint_rps / hz`` into ceil(change / that) sub-frames (position linear, slerp, gripper linear; a sub-step
        still above it is split again, up to MAX_PACE_DEPTH).  A step from or to a prediction that did not converge,
        or one above MAX_PACE_STEP_RAD (an IK branch change), stays as it is.
        -> (frames re-indexed, [(joints, (arms whose IK did not converge))] per frame or None without a ``start``,
        ``stretched`` entries of the waypoints that got more frames).  Only for a robot with arm mounts: the model is
        the one selected in the backend configuration."""
        if start is None:
            return frames, None, []
        model, rps = self.arm_model, (limits or self.limits).max_joint_rps
        cap = rps / hz

        def predict(q, targets):                     # -> (joints, the arms whose IK did not converge)
            joints, missed = dict(q), []
            for side in arms:
                joints[side], converged = model.solve(q[side], targets[side].pose())
                if not converged:
                    missed.append(side)
            return joints, tuple(missed)

        anchor, misses = predict(start[0], base)
        q = start[0] if misses else anchor               # no anchor: from the start joints (no first-step split)
        previous, out, predicted, waypoints = base, [], [], {}
        for frame in frames:
            info = waypoints.setdefault(frame.waypoint, {"before": 0, "after": 0, "need": 0.0, "joint": None})
            info["before"] += 1
            pending = [(frame.targets, 0)]
            while pending:
                goal, depth = pending.pop()
                joints, goal_misses = predict(q, goal)
                step, side, joint = max((abs(b - a), s, j) for s in arms
                                        for j, (a, b) in enumerate(zip(q[s], joints[s])))
                if cap < step <= MAX_PACE_STEP_RAD and not misses and not goal_misses and depth < MAX_PACE_DEPTH:
                    if depth == 0 and step > info["need"]:
                        info["need"], info["joint"] = step, f"{side} j{joint + 1}"
                    m = math.ceil(step / cap)
                    pending += [(goal if k == m else {s: blend(previous[s], goal[s], k / m) for s in SIDES},
                                 depth + 1) for k in range(m, 0, -1)]
                    continue
                out.append(frame if goal is frame.targets else
                           Frame(frame.action_id, frame.hz, goal, frame.arms, frame.grippers, 0, frame.waypoint))
                predicted.append((joints, goal_misses))
                info["after"] += 1
                previous, q, misses = goal, joints, goal_misses
            if len(out) > self.limits.max_action_frames:
                break                                    # too long anyway: submit refuses it
        for index, frame in enumerate(out):
            frame.index = index
        stretched = [{"waypoint": w, "requested_s": round(i["before"] / hz, 3), "used_s": round(i["after"] / hz, 3),
                      "reason": f"joint speed cap {rps:g} rad/s: {i['joint']} needs {i['need'] * hz:.2f} rad/s, "
                                f"+{i['after'] - i['before']} frames"}
                     for w, i in waypoints.items() if i["after"] > i["before"]]
        return out, predicted, stretched

    # -- station check: the straight TCP path through the station IK, joint-space legs -----------------------
    def _gate(self, start, predicted, arms):
        """Why a new action's frames need the station check (GATE_*: the local prediction of ``_pace`` -- ``start``
        joints, then ``predicted`` per frame -- sees an IK branch change coming), or None (most actions)."""
        model = self.arm_model
        for side in arms:
            margin0 = [min(v - lo, hi - v) for v, (lo, hi) in zip(start[0][side], model.limits)]
            previous = start[0][side]
            for k, (joints, misses) in enumerate([(start[0], ())] + predicted):
                q = joints[side]
                step = max(abs(a - b) for a, b in zip(q, previous))
                if misses or step > MAX_PACE_STEP_RAD:
                    return f"frame {k}: local IK " + ("not converged" if misses else f"step {step:.2f} rad")
                for j, (v, (lo, hi), m0) in enumerate(zip(q, model.limits, margin0)):
                    if min(v - lo, hi - v) < min(GATE_LIMIT_RAD, m0 - 0.01):    # moving toward that limit
                        return f"frame {k}: {side} j{j + 1} {min(v - lo, hi - v):.2f} rad from its limit"
                wrist, shoulder = model.singularity(q)
                if wrist < GATE_WRIST_DEG or shoulder < GATE_SHOULDER_M:
                    return f"frame {k}: {side} j4/j6 {wrist:.0f} deg, wrist centre {shoulder:.3f} m from j1"
                previous = q
        return None

    def _station_check(self, gate, start, base, frames, arms, hz, limits, until_contact, floor=None):
        """A required path check must succeed before the daemon may enqueue any frame."""
        with self._station_lock:
            try:
                if self._ik is None:
                    self._ik = reach.BackendIK(self.backend)
                return self._legs(self._ik, start, base, frames, arms, limits.max_joint_rps / hz, until_contact, floor)
            except RequestError:
                raise
            except Exception as error:
                self._ik = None
                raise RequestError(503, f"Backend IK check failed ({gate}): {error}", "DAEMON_ERROR") from error

    def _legs(self, ik, start, base, frames, arms, cap, until_contact, floor=None):
        """``_station_check``, leg (waypoint) by leg: ``reach.simulate`` from the start joints, then each answer; a leg
        whose straight line the station IK does not follow on one branch (a jump or a refusal) runs in joint space for
        the arm that failed. A contact probe requires a validated straight path."""
        q, grips, before, legs = start[0], {s: base[s].grip for s in SIDES}, dict(base), {}
        for frame in frames:
            legs.setdefault(frame.waypoint, []).append(frame)
        out, report, replaced = [], [], set()
        for waypoint, leg in legs.items():
            targets = [f.targets for f in leg]
            sim, fail = reach.simulate(ik, [{s: t[s] for s in arms} for t in targets], q, grips, before)
            straight = {}                                # arm -> the failure of its straight line
            while fail is not None:
                where = f"waypoint {waypoint} ({fail['arm']} arm)"
                if until_contact:
                    raise RequestError(422, reach.refusal(where, fail, "a contact probe moves straight only"),
                                       fail["code"])
                if fail["arm"] in straight:
                    raise RequestError(422, reach.refusal(where, straight[fail["arm"]], "a joint-space move there is "
                                                          "not safe either: " + fail["why"]),
                                       fail["code"], fail if "verdict" in fail else None)
                straight[fail["arm"]] = fail
                targets, planned, fail = self._joint_leg(ik, leg, before, q, grips, straight, cap, base, floor)
                if fail is None:
                    sim, fail = reach.simulate(ik, [{s: t[s] for s in arms} for t in targets], q, grips, before)
                    fail = fail or reach.off_plan(sim, planned)
            for side, why in straight.items():
                report.append({"waypoint": waypoint, "arm": side, "reason": "straight TCP line: " + why["why"],
                               "frames": len(targets)})
                replaced.add((waypoint, side))
            leg = [Frame(leg[0].action_id, leg[0].hz, t, leg[0].arms, leg[0].grippers, 0, waypoint)
                   for t in targets] if straight else leg
            for frame, joints in zip(leg, sim):          # the joints the device is expected to solve (catch-up gate)
                frame.joints = joints
            out += leg
            q, before = sim[-1], targets[-1]
        for index, frame in enumerate(out):
            frame.index = index
        return out, q, report, replaced

    def _joint_leg(self, ik, leg, before, q, grips, joint, cap, base, floor=None):
        """Leg ``leg`` (frames from the targets ``before`` and the simulated joints ``q``) with the ``joint`` arms in
        joint space (``reach.joint_leg``; TCP = the arm model's FK of each joint frame, the last the leg's own goal),
        the others along their frames resampled to the same count, grippers.  Its frames are guarded as the
        main path's (``reach.guard_leg``: from the action's start ``base`` / ``floor`` -- ``_floor_starts`` -- when the
        leg starts there, else from the leg's own start ``before`` with ``q`` when they fit it, else the model's IK;
        and its gripper command).  -> ([{side: Target}] per frame, {arm: planned joints}, None) or (None, None, failure: the
        goal's IK, FENCE or GRIPPER_FLOOR)."""
        goal_grips = {**grips, **{s: leg[-1].targets[s].grip for s in SIDES}}
        lines = {}
        for side in joint:
            lines[side], fail = reach.joint_leg(ik, side, q[side], leg[-1].targets[side].pose(), q, goal_grips,
                                                len(leg), cap, more_seeds=[joint[side].get("q")])
            if fail:
                return None, None, fail
        n = max(len(line) for line in lines.values())
        lines = {side: reach.joint_line(q[side], line[-1], n) for side, line in lines.items()}
        points, m, out = [before] + [f.targets for f in leg], len(leg), []
        for k in range(1, n + 1):
            i, r = divmod(k * m, n)                      # frame k at k*m/n of the way along the leg's own frames
            targets = dict(points[m]) if i == m else {s: blend(points[i][s], points[i + 1][s], r / n) for s in SIDES}
            if k < n:
                for side in joint:
                    targets[side] = Target.from_pose(reach.model_tcp(self.arm_model, lines[side][k - 1]),
                                                     targets[side].grip)
            out.append(targets)
        for side in joint:
            if self.fence.still(before[side].pose(), base[side].pose()):
                start_tcp, (q_start, g_start) = base[side].pose(), (floor or {}).get(side) or (None, None)
            else:                                          # a later waypoint's leg: from where the one before ends
                start_tcp, g_start = before[side].pose(), before[side].grip
                q_start = self.fence.joints_for(side, start_tcp, q[side], tol_m=fence.START_TOL_M)
            commands = side in leg[0].grippers
            fail = reach.guard_leg(self.fence, side, lines[side], [t[side] for t in out], start_tcp, q_start,
                                   start_grip=g_start, gripper=commands, grip=None if commands else g_start)
            if fail["verdict"] != fence.PASS:              # a contact verdict too: its 422 carries it (detail)
                return None, None, fail
        return out, lines, None

    # -- in-session reset ------------------------------------------------------------------------------------
    def reset_arms(self, body):
        """POST /reset {timeout_s?, dry_run?}: native reset of both arms + grippers to the zero pose (all joints 0)
        inside the session -- the device's /reset from the session owner, so the session goes on (never /stop).
        Cancels the queued / executing actions, holds the streamer's /target until the ones on their way are
        answered, posts /reset (the station checks the reset path for arm-arm collisions first and refuses it with 409
        + ``code`` COLLISION_RISK: outcome ``refused``, ``error_code``, nothing moved), waits for it (``wait_reset``)
        and re-syncs once the device is idle again (``_resync``).  ``dry_run``: only report the joints the reset would
        start from (``start``), nothing cancelled or sent.  -> summary; ``ok`` = the reset succeeded, re-synced, the
        session is active."""
        timeout_s, dry_run = body.get("timeout_s", RESET_TIMEOUT_S), body.get("dry_run", False)
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) \
                or not 0 < timeout_s <= MAX_RESET_TIMEOUT_S:
            raise RequestError(400, f"timeout_s must be > 0 and <= {MAX_RESET_TIMEOUT_S:g}")
        if not isinstance(dry_run, bool):
            raise RequestError(400, "dry_run must be true or false")
        summary = {"ok": False, "dry_run": dry_run, "outcome": None, "error": None, "error_code": None,
                   "duration_s": None, "cancelled": [], "interrupted": [], "start": None}
        with self.cond:
            self._check_submit(None)
            if not dry_run:
                summary["cancelled"] = [a.id for a in self.actions.values() if a.state == "queued"]
                summary["interrupted"] = [a.id for a in self.actions.values() if a.state == "executing"]
                self._abort_actions("cancelled: the agent reset the arms")
                self.reset_phase = "running"
                for side in SIDES:
                    self._motion_epoch[side] += 1
                self.cond.notify_all()
        try:
            if not dry_run:
                self.bridge.hold_targets(self.timeout + 1.0)
            state = self.bridge.state()
            self._process_state(state, "reset")
            with self.cond:
                if self.state != "running":
                    raise RequestError(409, f"session is not active ({self.state}: {self.ended['reason']})")
            measured = state_joints(state, False)
            q, source = (measured, "measured") if measured else (state_joints(state, True), "ideal_joints")
            summary["start"] = {"joints_from": source if q else None,
                                "joints": {s: [round(v, 4) for v in q[s]] for s in SIDES} if q else None}
            if dry_run:
                summary["ok"] = True
                return summary
            log("in-session reset: POST /reset")
            started, seen = time.monotonic(), False
            try:
                reply = self.bridge.request("POST", "/reset", {"owner": self.owner, "command_seq": self._next_seq(),
                                                               "command_id": f"reset-{uuid.uuid4().hex[:8]}"},
                                            timeout=10.0)
                seen = (reply.get("state") or {}).get("phase") == "resetting"
            except RobotError as error:
                if error.status:                         # refused: nothing moved, nothing to re-sync
                    summary.update(outcome="refused", error=f"device refused /reset: {error.message}",
                                   error_code=error.code)
                else:
                    summary["post_error"] = str(error)   # no reply: the reset may still run, so watch it
            if summary["outcome"] is None:
                result, last = wait_reset(lambda: self.bridge.state(), state, started,
                                          timeout_s, seen_resetting=seen)
                summary.update(result, **reset_pose(last))
                with self.cond:
                    self.reset_phase = "resync"
                if last:
                    self._process_state(last, "reset")   # re-syncs now unless the device is still resetting
        finally:
            if not dry_run:
                with self.cond:
                    if self.reset_phase == "running":
                        self.reset_phase = None
                self.bridge.release_targets()
        with self.cond:
            active = self.state == "running"
            summary.update(active=active, reset=self.reset_phase,
                           session_ended=None if active else self.ended["reason"],
                           commanded={s: t.as_dict() for s, t in self.commanded.items()})
            if not active:
                summary["error"] = (summary["error"] + "; " if summary["error"] else "") \
                    + f"session ended: {self.ended['reason']}"
            summary["ok"] = summary["outcome"] == "success" and active and not self.reset_phase
        log(f"in-session reset: {summary['outcome']}" + (f" ({summary['error']})" if summary["error"] else ""))
        return summary

    def _resync(self):                                  # caller holds the lock
        """After an in-session reset (device idle again): the next action starts from the measured TCP and the
        grippers are left to the device until the agent sets them (as at session start)."""
        self.commanded = {side: Target.from_pose(m["pose"], m["gripper"])
                          for side, m in self.measured.items()}
        self.gripper_commanded = {side: False for side in SIDES}
        self.queue_joints = None
        self.reset_phase = None
        self.cond.notify_all()
        log("in-session reset: commanded re-synced to the measured TCP")
