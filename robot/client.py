"""Agent-side sessions and observations for one configured backend."""
from __future__ import annotations
import base64
import os
from pathlib import Path
import shutil
import time
import uuid

from .geometry import for_robot as robot_geometry
from .motion import state_grips
from .backend import (HTTPBackend as Bridge, RobotBackend, RobotError, endpoints,
                      http_request, read_token, require_ack, run_refusal)
PACKAGE_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = Path(os.environ.get("COHERE_RUNTIME_DIR", str(PACKAGE_DIR.parent / ".runtime")))
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
TERMINAL = ("completed", "cancelled", "failed", "interrupted")
STOP_FENCE_MS = 3_600_000


def command_seq():
    # The device rejects a seq at or below the last stop it saw for this owner; wall-clock milliseconds stay
    # increasing across processes that share one owner.
    return int(time.time() * 1000)


def device_summary(state):
    """The parts of a device /state an agent cares about."""
    contract = state.get("contract") or {}
    session = state.get("session") if isinstance(state.get("session"), dict) else None
    return {"connected": bool(state.get("connected")), "phase": state.get("phase"),
            "tracking": bool(state.get("tracking")), "protocol": state.get("protocol"),
            "motion_enabled": contract.get("motion_enabled") is True,
            "motion_blocker": contract.get("motion_blocker"),
            "session": None if session is None else {k: session.get(k) for k in
                                                     ("id", "owner", "label", "state", "reason", "targets")},
            "control_owner": state.get("control_owner"), "message": state.get("message")}


def end_result(reply):
    """Session shutdown needs both backend acknowledgements and, for CLI clients, daemon exit."""
    ended = reply.get("ended") or {}
    errors = []
    for key, operation in (("session_end", "session end"), ("stop", "device stop")):
        if ended.get(key + "_sent") is not True:
            errors.append(f"{operation}: {ended.get(key + '_error') or 'unconfirmed'}")
    session = ended.get("device_session")
    inactive = "device_session" in ended and (session is None or
                                               isinstance(session, dict) and session.get("state") == "ended")
    if not inactive:
        errors.append(ended.get("device_state_error") or "device did not confirm the session ended")
    if reply.get("daemon_exited") is False:
        errors.append("session daemon still running")
    if reply.get("ok", True) is not True and not errors:
        errors.append(reply.get("error") or "session shutdown failed")
    reply = {**reply, "session_ended": inactive}
    if errors:
        return {**reply, "ok": False, "error": reply.get("error") or "; ".join(errors), "error_code": "DAEMON_ERROR"}
    return {**reply, "ok": True}


# -- native reset (``AgentSession.reset`` and the session daemon's in-session reset) ----------------------------
def wait_reset(poll, before, started, wait_s, poll_s=0.5, seen_resetting=False):
    """Wait for a native reset (``POST /reset`` sent at monotonic ``started``) to finish and judge it.

    ``poll()`` -> a device /state (a RobotError is a relay stall: polled again); ``before``: the /state read before
    the reset (its events and ``last_reset`` report tell this reset from earlier ones); ``seen_resetting``: the /reset
    reply already showed phase ``resetting``.  -> ({"duration_s", "events" (new device events), "message",
    "outcome": "success" | "failed" | "timeout", "error"}, the last /state polled).
    """
    baseline_event = max([e.get("time") or 0 for e in before.get("events") or []], default=0)
    baseline_report = (before.get("last_reset") or {}).get("started_at")

    def new_events(snapshot):
        return [e.get("message") or "" for e in snapshot.get("events") or []
                if (e.get("time") or 0) > baseline_event]

    last, last_error, finished = {}, None, False
    deadline = started + float(wait_s)
    while time.monotonic() < deadline:
        try:
            last = poll()
            last_error = None
        except RobotError as error:
            last_error = str(error)                       # relay stall while the arms move: keep polling
            time.sleep(poll_s)
            continue
        if last.get("phase") == "resetting" or last.get("busy"):
            seen_resetting = True
        else:
            report = last.get("last_reset") or {}
            observed = seen_resetting or report.get("started_at") not in (None, baseline_report)
            if observed:                                  # (first polls may still show the pre-reset 'ready')
                finished = True
                break
            if not last.get("connected"):
                break
        time.sleep(poll_s)
    events = new_events(last)
    result = {"duration_s": round(time.monotonic() - started, 2), "events": events, "message": last.get("message"),
              "outcome": None, "error": None}
    report = last.get("last_reset") or {}
    new_report = report if report.get("started_at") not in (None, baseline_report) else {}
    if not finished:
        result["outcome"] = "timeout" if last.get("connected", True) else "failed"
        result["error"] = (f"reset did not finish within {wait_s:g} s (phase {last.get('phase')}, "
                           f"last poll error {last_error})" if last.get("connected", True)
                           else f"device disconnected during the reset: {last.get('message')}")
    elif new_report.get("success") is False or not last.get("connected") \
            or last.get("phase") != "ready":
        result["outcome"] = "failed"
        result["error"] = (new_report.get("error")
                           or last.get("message") or f"phase {last.get('phase')}")
    elif new_report.get("success") is True:
        result["outcome"] = "success"
    else:
        result["outcome"] = "failed"
        result["error"] = f"the device reported no reset result (message {last.get('message')!r})"
    return result, last


def reset_pose(state):
    """Per-arm joints / gripper / TCP of a device /state and the largest |joint| (rad) from zero."""
    measured = state.get("state") or {}
    tcp = state.get("tcp") or {}
    grips = state_grips(state)
    arms, gap = {}, None
    for side in ("left", "right"):
        joints = [round(float(v), 4) for v in measured.get(side + "_arm_joint_state") or []]
        gripper = grips[side]
        side_tcp = tcp.get(side) or {}
        arms[side] = {"joints": joints, "gripper": None if gripper is None else round(gripper, 3),
                      "tcp_xyz_m": [round(float(v), 4) for v in side_tcp.get("xyz_m") or []],
                      "tcp_rpy_deg": [round(float(v), 2) for v in side_tcp.get("rpy_deg") or []]}
        if joints:
            gap = max(gap or 0.0, max(abs(v) for v in joints))
    return {"arms": arms, "max_abs_joint_rad": None if gap is None else round(gap, 4)}


class AgentSession:
    """Client of a session daemon's agent API, plus ``reset()``.

    ``api_url`` attaches to a running daemon (what the CLI does, from ``.runtime/<robot>.json``); without it,
    ``start()`` runs a ``SessionDaemon`` in this process.  ``daemon_options`` go to ``SessionDaemon``.
    """

    def __init__(self, robot, *, api_url=None, bridge_url=None, token_file=None, backend: RobotBackend | None = None,
                 owner=None, timeout=10.0, idle_timeout=0.0, **daemon_options):
        if refusal := run_refusal(robot):         # every agent-side session, whatever path made it
            raise RobotError(0, refusal, "INVALID_ARGS")
        self.robot = robot
        if backend is not None and token_file and not bridge_url:
            bridge_url = "in-process"
        if not (bridge_url and token_file):
            resolved = endpoints(robot)
            bridge_url, token_file = resolved["bridge_url"], resolved["token_file"]
        self.bridge_url = bridge_url.rstrip("/")
        self.backend = backend or Bridge(bridge_url, token_file, timeout)
        self.token_file = Path(token_file)
        self.api_url = api_url.rstrip("/") if api_url else None
        self.owner = owner
        self.timeout = float(timeout)
        self.idle_timeout = idle_timeout
        self.daemon_options = daemon_options
        self.daemon = None

    # -- transport -------------------------------------------------------------------------------------------
    def api(self, method, path, body=None, timeout=None, monitor=False, raw=False):
        if not self.api_url:
            raise RobotError(0, "no session daemon (start() one, or attach with api_url)")
        if method == "POST" and path in ("/action", "/reset") and self.daemon is None:
            if path == "/action" or not isinstance(body, dict) or body.get("dry_run") is not True:
                robot_geometry(self.robot)
        return http_request(self.api_url, method, path, body, token=read_token(self.token_file),
                            timeout=self.timeout if timeout is None else timeout, monitor=monitor, raw=raw)

    def bridge(self, method, path, body=None, bridge_url=None, **kwargs):
        if bridge_url is not None and bridge_url != self.bridge_url:
            raise RobotError(0, "Cannot redirect a configured backend", "CONFIG")
        if method == "POST" and (path in ("/target", "/reset") or
                                 (path == "/session" and (body or {}).get("action") == "start")):
            robot_geometry(self.robot)
        return self.backend.request(method, path, body, **kwargs)

    def device_state(self, timeout=5.0):
        return device_summary(self.backend.state(timeout))

    def status(self, monitor=False):
        return self.api("GET", "/status", monitor=monitor)

    @property
    def alive(self):
        return self.daemon is not None and self.daemon.alive

    # -- session ---------------------------------------------------------------------------------------------
    def start(self, instruction):
        """Run a SessionDaemon in this process (preflight, /session start, heartbeat, streamer)."""
        if self.daemon is not None:
            raise RobotError(0, "this AgentSession was already started; use a new one")
        from .daemon import SessionDaemon
        daemon = SessionDaemon(self.robot, instruction, bridge_url=self.bridge_url, token_file=self.token_file,
                               backend=self.backend, owner=self.owner,
                               idle_timeout=self.idle_timeout, **self.daemon_options)
        daemon.start()
        self.daemon, self.api_url, self.owner = daemon, daemon.api_url, daemon.owner
        return self.status(monitor=True)

    def close(self, reason="closed by client"):
        """In-process daemon: end the session (/session end + /stop) and stop its threads."""
        if self.daemon is not None:
            self.daemon.request_end(reason, kind="agent")
            self.daemon.wait(15.0)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if self.alive:
            try:
                if kind is None:
                    self.finish()
                else:
                    self.cancel()
            except RobotError:
                pass
        self.close("context exited" if kind is None else f"context exited with {kind.__name__}")
        return False

    # -- observations ----------------------------------------------------------------------------------------
    def save_images(self, obs, save_dir, cameras=CAMERAS):
        directory = Path(save_dir)
        directory.mkdir(parents=True, exist_ok=True)
        paths = {}
        for camera in cameras:
            if camera not in obs.get("cameras", ()):
                continue
            path = directory / f"{obs['seq']:06d}_{camera}.jpg"
            source = (obs.get("images") or {}).get(camera)
            if source and Path(source).is_file():
                shutil.copyfile(source, path)
            else:
                tmp = path.with_suffix(".jpg.tmp")
                tmp.write_bytes(self.api("GET", f"/obs/{obs['seq']}/{camera}.jpg", raw=True))
                tmp.replace(path)
            paths[camera] = str(path)
        return paths

    def save_depths(self, obs, save_dir, cameras=CAMERAS):
        directory = Path(save_dir)
        directory.mkdir(parents=True, exist_ok=True)
        paths = {}
        available = set(obs.get("depths") or ()) | set(obs.get("depth_urls") or ())
        for camera in cameras:
            if camera not in available:
                continue
            path = directory / f"{obs['seq']:06d}_{camera}_depth.png"
            source = (obs.get("depths") or {}).get(camera)
            if source and Path(source).is_file():
                shutil.copyfile(source, path)
            else:
                tmp = path.with_suffix(".png.tmp")
                tmp.write_bytes(self.api("GET", f"/obs/{obs['seq']}/{camera}_depth.png", raw=True))
                tmp.replace(path)
            paths[camera] = str(path)
        return paths

    def _images(self, obs, save_dir, cameras, depth=False):
        if not cameras:
            obs["images"] = {}
            obs["depths"] = {}
        elif save_dir:
            obs["images"] = self.save_images(obs, save_dir, cameras)
            obs["depths"] = self.save_depths(obs, save_dir, cameras) if depth else {}
        else:
            obs["images"] = {c: p for c, p in (obs.get("images") or {}).items() if c in cameras}
            obs["depths"] = {c: p for c, p in (obs.get("depths") or {}).items() if c in cameras}
        return obs

    def observe(self, after=None, wait=10.0, save_dir=None, cameras=CAMERAS, depth=False, full=()):
        """Newest snapshot (with seq > after, waiting up to ``wait`` s); ``images`` are JPEG paths.  ``depth=True``: a
        fresh snapshot with ``depths`` (16-bit mm PNG paths) of ``cameras`` fetched right after it; a camera whose depth
        would not match its RGB and arm pose has none (``depth_error`` "STALE: ...").  ``full`` (cameras): a fresh
        snapshot with ``full`` = {camera: full-resolution JPEG path} of the same frames, where the device has them;
        ``camera_meta[camera]["full"]`` = {size, crop: [x0, y0, w, h] of the regular image in it}."""
        query = (f"/obs?wait={float(wait):g}" + ("" if after is None else f"&after={int(after)}")
                 + (f"&depth=1&cameras={','.join(cameras)}" if depth else "")
                 + (f"&full={','.join(full)}" if full else ""))
        obs = self.api("GET", query, timeout=float(wait) + self.timeout)
        if obs.get("timeout"):
            raise RobotError(408, f"no observation newer than {after} within {wait:g} s "
                                  f"(latest {obs.get('latest_seq')}, active {obs.get('active')}); leave out after "
                                  "for the latest one, or wait longer")
        return self._images(obs, save_dir, cameras, depth=depth)

    def observation(self, seq, save_dir=None, cameras=CAMERAS, depth=False):
        return self._images(self.api("GET", f"/obs/{int(seq)}"), save_dir, cameras, depth=depth)

    def observe_depth(self, camera="cam_head"):
        """Return (metadata, PNG bytes) for the latest device depth frame of one camera, fetched on demand."""
        if camera not in CAMERAS:
            raise RobotError(400, f"unknown camera {camera!r}")
        try:
            frame = self.api("GET", f"/depth/{camera}")
        except RobotError as error:
            if error.status == 404:
                raise RobotError(404, "this session daemon has no depth endpoint", "DEPTH_UNAVAILABLE") from None
            raise
        try:
            png = base64.b64decode(frame.pop("png_base64"), validate=True)
        except (KeyError, TypeError, ValueError):
            raise RobotError(502, "session daemon returned invalid depth data", "DEPTH_INVALID") from None
        return frame, png

    def listen(self, duration_s=None, *, background=False, clip_id=None):
        """Return (metadata, mono PCM16 WAV bytes). background=True starts a bounded clip
        and returns (metadata, None) on the first samples. Read it with listen(clip_id=...)."""
        from . import audio
        if refusal := run_refusal(self.robot):
            raise RobotError(0, refusal, "INVALID_ARGS")
        if not audio.supported(self.robot):
            raise RobotError(503, "This robot has no configured microphone.", "AUDIO_UNAVAILABLE")
        body = {}
        if duration_s is not None:
            body["duration_s"] = duration_s
        if background is not False:
            body["background"] = background
        if clip_id is not None:
            body["clip_id"] = clip_id
        try:
            meta = self.api("POST", "/audio", body, timeout=audio.MAX_SECONDS + audio.START_TIMEOUT + 6)
        except RobotError as error:
            if error.status == 404 and not error.code:
                raise RobotError(404, "This session daemon has no microphone endpoint.", "AUDIO_UNAVAILABLE") from None
            raise
        try:
            if not meta["clip_id"] or meta["started_at"] is None or meta["sample_rate_hz"] != audio.RATE:
                raise ValueError
            if background:
                return meta, None
            wav = base64.b64decode(meta.pop("wav_base64"), validate=True)
            if not wav.startswith(b"RIFF") or wav[8:12] != b"WAVE" or len(wav) != 44 + meta["frames"] * 2:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise RobotError(502, "Invalid microphone recording.", "AUDIO_UNAVAILABLE") from None
        return meta, wav

    def cameras(self, names=None, depth=True, roi=None, geometry=None, after=None, wait=10.0):
        """Grab RGB-D ``{camera: Frame}`` (aligned with fast-RUA's ``r.cameras()``)."""
        from . import rgbd
        return rgbd.grab(self.robot, names, depth=depth, roi=roi, session=self, geometry=geometry,
                         after=after, wait_s=wait)

    # -- actions ---------------------------------------------------------------------------------------------
    def submit(self, waypoints, hz=None, id=None, replace=False, speed=None, until_contact=False):
        body = {"waypoints": waypoints}
        if speed is not None:
            body["speed"] = speed                   # factor on the daemon's speed caps (limits.speed_max)
        if hz is not None:
            body["hz"] = hz
        if id is not None:
            body["id"] = id
        if replace:
            body["replace"] = True
        if until_contact:
            body["until_contact"] = True
        return self.api("POST", "/action", body)

    def wait_action(self, action_id, timeout=120.0):
        """Wait for a terminal action state (long-polls the daemon)."""
        deadline = time.monotonic() + float(timeout)
        while True:
            remaining = deadline - time.monotonic()
            state = self.api("GET", f"/action/{action_id}?wait={max(0.0, min(10.0, remaining)):.1f}",
                             timeout=self.timeout + 10.0)
            if state["state"] in TERMINAL:
                return state
            if time.monotonic() > deadline:
                raise RobotError(408, f"action {action_id} still {state['state']} after {timeout:g} s "
                                      f"({state['frames_sent']}/{state['frames_total']} frames sent); it may still be "
                                      "moving: check status before the next move")

    def act(self, waypoints, hz=None, wait=True, timeout=None, id=None, replace=False, save_dir=None,
            cameras=CAMERAS, speed=None, until_contact=False):
        """Submit waypoints; with ``wait`` block until done and return the action + the post-action snapshot."""
        reply = self.submit(waypoints, hz=hz, id=id, replace=replace, speed=speed, until_contact=until_contact)
        if not wait:
            return {"submitted": reply}
        limit = timeout if timeout is not None else float(reply.get("eta_s") or 0) + 60.0
        final = self.wait_action(reply["id"], timeout=limit)
        result = {"submitted": reply, "action": final, "obs": None}
        if final["state"] == "completed" and final.get("completion_obs_seq") is not None:
            try:
                result["obs"] = self.observation(final["completion_obs_seq"], save_dir, cameras)
            except RobotError:
                result["obs"] = self.observe(wait=0, save_dir=save_dir, cameras=cameras)
        return result

    def move(self, arm, pose=None, gripper=None, duration_s=None, until_contact=False, **kwargs):
        if arm not in ("left", "right"):
            raise RobotError(0, "arm must be 'left' or 'right'")
        target = {}
        if pose is not None:
            target["pose"] = list(pose)
        if gripper is not None:
            target["gripper"] = gripper
        waypoint = {arm: target}
        if duration_s is not None:
            waypoint["duration_s"] = duration_s
        return self.act([waypoint], until_contact=until_contact, **kwargs)

    def cancel(self):
        return self.api("POST", "/cancel", {})

    def done(self, drain=False):
        """Accept no new actions (``drain``: the queued ones still play); the session stays open."""
        return self.api("POST", "/done", {"drain": bool(drain)})

    def finish(self, drain=False, wait_s=20.0):
        """End the session: /done, then the daemon sends /session end + /stop and exits."""
        reply = self.api("POST", "/end", {"drain": bool(drain), "wait_s": float(wait_s),
                                          "reason": "finished by agent"}, timeout=float(wait_s) + 15.0)
        if self.daemon is not None:
            self.daemon.wait(15.0)
        return end_result(reply)

    def stop(self):
        """Request an immediate stop for this owner and end the daemon."""
        if not self.owner:
            raise RobotError(0, "no session owner known; nothing to stop")
        bridge_url = self.bridge_url
        error = None
        try:
            ack = self.bridge("POST", "/stop", {"owner": self.owner, "command_seq": command_seq() + STOP_FENCE_MS},
                              bridge_url=bridge_url, timeout=5.0)
            require_ack(ack, "/stop")
        except RobotError as failure:
            error = str(failure)
        ended = None
        try:
            ended = self.api("POST", "/end", {"reason": "emergency stop", "wait_s": 5.0}, timeout=15.0)
        except RobotError as failure:
            ended = {"ok": False, "error": str(failure)}
        if self.daemon is not None:
            self.daemon.wait(15.0)
        ended = end_result(ended)
        cleanup_error = None if ended["ok"] else f"session cleanup failed: {ended['error']}"
        return {"ok": error is None and ended["ok"], "stop_sent": error is None, "stop_error": error,
                "error": error or cleanup_error, "bridge_url": bridge_url, "ended": ended}

    # -- reset -----------------------------------------------------------------------------------------------
    def reset_arms(self, timeout_s=60.0, dry_run=False):
        """In-session native reset of both arms + grippers to zero through the daemon (``POST /reset``): the session
        goes on (no /session end, no /stop); the station checks the reset path first (refused: ``error_code``).
        ``dry_run``: only the joints the reset would start from."""
        return self.api("POST", "/reset", {"timeout_s": float(timeout_s), "dry_run": bool(dry_run)},
                        timeout=float(timeout_s) + 30.0)

    def reset_precheck(self, bridge_url=None, own_owners=()):
        """Reject a reset when the device is unavailable or has a different owner."""
        robot_geometry(self.robot)
        bridge_url = bridge_url or self.bridge_url
        state = self.bridge("GET", "/state", bridge_url=bridge_url, timeout=5.0)
        if state.get("protocol") != 2:
            raise RobotError(0, "The backend must support owner-locked sessions")
        contract = state.get("contract") or {}
        session = state.get("session") if isinstance(state.get("session"), dict) else {}
        if not state.get("connected"):
            raise RobotError(0, "device is not connected")
        if contract.get("motion_enabled") is not True:
            raise RobotError(0, f"device is observe-only: {contract.get('motion_blocker')}")
        if state.get("phase") in ("connecting", "resetting", "disconnecting") or state.get("busy"):
            raise RobotError(0, f"device is busy (phase {state.get('phase')}, busy {bool(state.get('busy'))}): "
                                f"{state.get('message')}")
        if session.get("state") == "active" and session.get("owner") not in own_owners:
            raise RobotError(0, f"an agent session of another owner is active ({session.get('label') or ''} "
                                f"owner {session.get('owner')}); end it first (a reset would take it over)")
        return state

    def reset(self, wait_s=120.0, poll_s=0.5, ended_session=None):
        """Native reset of both arms to the zero configuration, then leave the robot idle.

        Check that the device can take a reset (connected, motion
        enabled, not busy/resetting); end this client's in-process session first if it is running (``finish``);
        POST /reset; wait for the reset to finish; POST /stop with the same owner so the device stops PD-tracking
        the zero pose (the arms hold position).  ``ended_session``: the caller already ended the agent session.

        Raises RobotError when the device refuses before anything moved.  Otherwise returns a summary with ``ok``
        (False on a failed or timed-out reset; /stop is still sent).
        """
        bridge_url = self.bridge_url
        own = (self.owner,) if self.owner else ()
        self.reset_precheck(bridge_url, own_owners=own)
        if self.alive:
            try:
                ended_session = self.finish()
            except RobotError as error:
                ended_session = {"error": str(error)}
                self.close("reset requested")
        if ended_session is not None and not ended_session.get("ok"):
            raise RobotError(0, ended_session.get("error") or "Session shutdown unconfirmed", "DAEMON_ERROR")
        state = self.reset_precheck(bridge_url, own_owners=own)
        owner = uuid.uuid4().hex                          # the reset's own owner; /stop below uses it too
        summary = {"ok": False, "robot": self.robot, "bridge_url": bridge_url,
                   "owner": owner, "ended_session": ended_session, "outcome": None, "error": None,
                   "before": {"phase": state.get("phase"), "tracking": bool(state.get("tracking")),
                              "message": state.get("message")}}

        started = time.monotonic()
        seen_resetting = False
        try:
            reply = self.bridge("POST", "/reset", {"owner": owner, "command_seq": command_seq(),
                                                   "command_id": uuid.uuid4().hex}, bridge_url=bridge_url,
                                timeout=10.0)
            seen_resetting = (reply.get("state") or {}).get("phase") == "resetting"
        except RobotError as error:
            if error.status:                              # refused: nothing started
                summary["stop"] = self._reset_stop(bridge_url, owner)
                raise RobotError(error.status, f"device refused /reset: {error.message}", error.code) from None
            summary["post_error"] = str(error)            # no reply: the reset may still run, so watch it
        result, last = wait_reset(lambda: self.bridge("GET", "/state", bridge_url=bridge_url, timeout=5.0), state,
                                  started, wait_s, poll_s, seen_resetting)
        summary.update(result)
        summary["stop"] = self._reset_stop(bridge_url, owner)
        try:                                              # the device is idle once tracking is off
            for _ in range(10):
                final = self.bridge("GET", "/state", bridge_url=bridge_url, timeout=5.0)
                if not final.get("tracking"):
                    break
                time.sleep(0.3)
        except RobotError as error:
            final = last
            summary["final_state_error"] = str(error)
        summary.update(reset_pose(final))
        summary["phase_after"] = final.get("phase")
        summary["tracking_after"] = bool(final.get("tracking"))
        summary["ok"] = summary["outcome"] == "success" and summary["stop"]["sent"] and not summary["tracking_after"]
        if summary["outcome"] == "success" and not summary["ok"]:
            summary["error"] = ("reset finished but the device is still tracking the zero pose: /stop "
                                + ("failed: " + str(summary["stop"].get("error")) if not summary["stop"]["sent"]
                                   else "did not take effect"))
        return summary

    def _reset_stop(self, bridge_url, owner):
        try:
            ack = self.bridge("POST", "/stop", {"owner": owner, "command_seq": command_seq()}, bridge_url=bridge_url,
                              timeout=5.0)
            require_ack(ack, "/stop")
            return {"sent": True}
        except RobotError as error:
            return {"sent": False, "error": str(error)}
