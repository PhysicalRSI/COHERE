"""Command-line interface for a configured COHERE robot. Prints one JSON reply per command."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from .backend import backend_config, require_ack
from .client import (AgentSession, RobotError, RUNTIME_DIR, PACKAGE_DIR, CAMERAS, command_seq,
                     end_result, run_refusal)


def _out(payload, code=0):
    print(json.dumps(payload, ensure_ascii=False))
    return code


def _r(values, digits=4):
    return None if values is None else [round(float(v), digits) for v in values]


# -- daemon state files ------------------------------------------------------------------------------------
def state_path(robot):
    return RUNTIME_DIR / f"{robot}.json"


def read_state(robot):
    try:
        return json.loads(state_path(robot).read_text())
    except (OSError, ValueError):
        return None


def write_state(name, **values):
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    current = read_state(name) or {}
    current.update(values, updated_at=time.time())
    tmp = state_path(name).with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(current, ensure_ascii=False, indent=1))
    tmp.replace(state_path(name))
    return current


def pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:                                             # a zombie child of this process is not alive
        done, _ = os.waitpid(pid, os.WNOHANG)
        return done == 0
    except ChildProcessError:
        return True


def daemon_alive(state):
    return bool(state) and state.get("status") in ("starting", "running") and pid_alive(state.get("pid"))


def pick_robot(args):
    """--robot, else $COHERE_ROBOT (a coevolve run's robot, as tools._common.pick_robot), else the one live daemon (or the
    one session state there is).  In a run another robot is refused by its AgentSession (client.run_refusal), which
    every command makes before it sends anything; ``session start`` checks first."""
    if robot := getattr(args, "robot", None) or os.environ.get("COHERE_ROBOT"):
        return robot
    states = [read_state(p.stem) for p in sorted(RUNTIME_DIR.glob("*.json"))] if RUNTIME_DIR.is_dir() else []
    states = [s for s in states if s and s.get("robot")]
    live = [s["robot"] for s in states if daemon_alive(s)]
    if len(live) == 1:
        return live[0]
    if not live and len(states) == 1:
        return states[0]["robot"]
    raise RobotError(0, "pass --robot (sessions: " + (", ".join(s["robot"] for s in states) or "none") + ")")


def session_for(robot):
    """An AgentSession attached to the robot's daemon (its API url, token and owner from the state file)."""
    state = read_state(robot) or {}
    if state.get("default_bridge_url") and state.get("token_file"):
        return AgentSession(robot, api_url=state.get("api_url"), bridge_url=state["default_bridge_url"],
                            token_file=state["token_file"], owner=state.get("owner"))
    return AgentSession(robot, api_url=state.get("api_url"), owner=state.get("owner"))


def summarize_obs(obs):
    if not obs:
        return None
    arms = {side: {"pose": _r(arm.get("pose")), "gripper": arm.get("gripper"), "joints": _r(arm.get("joints"))}
            for side, arm in (obs.get("arms") or {}).items()}
    return {"seq": obs["seq"], "session": obs.get("session"), "age_s": obs.get("age_s"),
            "state_age_s": obs.get("state_age_s"), "instruction": obs.get("instruction"), "measured": arms,
            "commanded": obs.get("commanded"), "images": obs.get("images", {}),
            **({"image_error": obs["image_error"]} if obs.get("image_error") else {})}


# -- daemon ------------------------------------------------------------------------------------------------
def run_daemon(args):
    from .daemon import SessionDaemon
    robot = args.robot
    if refusal := run_refusal(robot):               # before its state file: it may be another live daemon's
        print(f"start failed: {refusal}", flush=True)
        return 1
    write_state(robot, robot=robot, pid=os.getpid(), status="starting", reason=None, end_kind=None, ended=None,
                instruction=args.instruction, started_at=time.time(), idle_timeout=args.idle_timeout)
    try:
        daemon = SessionDaemon(robot, args.instruction, idle_timeout=args.idle_timeout, obs_hz=args.obs_hz,
                               state_hz=args.state_hz)
        write_state(robot, owner=daemon.owner, token_file=str(daemon.token_file),
                    default_bridge_url=daemon.default_bridge_url)
        status = daemon.start()
    except Exception as error:   # report every start failure through the state file
        write_state(robot, status="failed", reason=str(error), ended_at=time.time())
        print(f"start failed: {error}", flush=True)
        return 1
    signal.signal(signal.SIGTERM, lambda *_: daemon.request_end("session stop requested (SIGTERM)", kind="agent"))
    signal.signal(signal.SIGINT, lambda *_: daemon.request_end("session stop requested (SIGINT)", kind="agent"))
    write_state(robot, status="running", session=status["session"], protocol=status["protocol"],
                bridge_url=status["bridge_url"],
                api_url=status["api_url"])
    next_update = time.monotonic() + 5.0
    while not daemon.wait(0.5):
        if time.monotonic() >= next_update:
            next_update = time.monotonic() + 5.0
            write_state(robot, heartbeats_ok=daemon.heartbeats_ok, heartbeats_failed=daemon.heartbeats_failed,
                        targets_sent=daemon.targets_sent)
    ended = daemon.ended or {}
    write_state(robot, status="stopped", reason=ended.get("reason"), end_kind=ended.get("kind"), ended=ended,
                ended_at=time.time(), heartbeats_ok=daemon.heartbeats_ok,
                heartbeats_failed=daemon.heartbeats_failed, targets_sent=daemon.targets_sent)
    print(f"stopped: {ended.get('reason')}", flush=True)
    return 0


def session_start(args):
    robot = args.robot_name
    if refusal := run_refusal(robot):                  # before a daemon is spawned (its AgentSession comes later)
        raise RobotError(0, refusal, "INVALID_ARGS")
    existing = read_state(robot)
    if daemon_alive(existing):
        raise RobotError(0, f"{robot} already has a session daemon (pid {existing['pid']}); "
                            "run 'session stop' first")
    backend_config(robot)                              # validate configuration before spawning the daemon
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    try:
        state_path(robot).unlink()
    except FileNotFoundError:
        pass
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PACKAGE_DIR.parent) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    log = open(RUNTIME_DIR / f"{robot}.log", "ab")
    process = subprocess.Popen(
        [sys.executable, "-m", "robot", "_daemon", robot, args.instruction,
         "--idle-timeout", str(args.idle_timeout), "--obs-hz", str(args.obs_hz), "--state-hz", str(args.state_hz)],
        cwd=str(PACKAGE_DIR.parent), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
        start_new_session=True)
    log.close()
    deadline = time.monotonic() + args.start_timeout
    while time.monotonic() < deadline:
        state = read_state(robot) or {}
        if state.get("status") in ("running", "failed", "stopped"):
            break
        if process.poll() is not None:
            break
        time.sleep(0.1)
    state = read_state(robot) or {}
    if state.get("status") != "running":
        if process.poll() is None and state.get("status") in (None, "starting"):
            process.terminate()
        return _out({"ok": False, "error": state.get("reason") or "session daemon did not start",
                     "log": str(RUNTIME_DIR / f"{robot}.log"), "state": state}, 1)
    obs = session_for(robot).observe(wait=5)
    return _out({"ok": True, "robot": robot, "pid": state["pid"], "session": state.get("session"),
                 "protocol": state.get("protocol"), "bridge_url": state.get("bridge_url"),
                 "api_url": state.get("api_url"), "idle_timeout_s": args.idle_timeout, "obs": summarize_obs(obs)})


def wait_daemon_exit(robot, wait_s, pid=None):
    """Wait for the daemon to exit by itself; SIGTERM it after ``wait_s``.  -> note or None."""
    state = read_state(robot) or {}
    pid = pid or state.get("pid")
    deadline = time.monotonic() + wait_s
    while pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    if not pid_alive(pid):
        return None
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 10
    while pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    return "daemon did not exit in time; sent it SIGTERM"


def daemon_exit(robot, state):
    """Wait for an external daemon only. A process exit does not confirm device shutdown."""
    pid = state.get("pid")
    if pid == os.getpid():
        return {}
    note = wait_daemon_exit(robot, 15.0, pid)
    return {"daemon_exited": not pid_alive(pid), **({"note": note} if note else {})}


def end_daemon_session(robot, wait_s=20.0, drain=False, reason="finished by agent"):
    """End a live session daemon cleanly (POST /end: /session end + /stop) and wait until it has exited."""
    state = read_state(robot) or {}
    session = session_for(robot)
    try:
        reply = session.api("POST", "/end", {"drain": bool(drain), "wait_s": float(wait_s), "reason": reason},
                            timeout=float(wait_s) + 20.0)
    except RobotError as error:                        # API gone: the daemon's SIGTERM path ends the session
        reply = {"ok": False, "error": str(error)}
    reply.update(daemon_exit(robot, state))
    final = read_state(robot) or {}
    ended = reply.get("ended") or {}
    if final.get("pid") == state.get("pid"):
        ended = final.get("ended") or ended
    reply.update(pid=state.get("pid"), ended=ended,
                 daemon_status=final.get("status"), daemon_reason=final.get("reason"),
                 session_end_sent=ended.get("session_end_sent"), stop_sent=ended.get("stop_sent"))
    return end_result(reply)


def _end_command(args, **options):
    robot = pick_robot(args)
    state = read_state(robot)
    if not daemon_alive(state):
        return _out({"ok": False, "robot": robot, "error": "no live session daemon",
                     "error_code": "NO_SESSION", "state": state}, 1)
    reply = end_daemon_session(robot, **options)
    return _out({**reply, "robot": robot, "state": read_state(robot)}, 0 if reply["ok"] else 1)


def session_stop(args):
    return _end_command(args, wait_s=10.0, reason="session stop requested")


# -- one-shot commands -------------------------------------------------------------------------------------
def cmd_status(args):
    robot = pick_robot(args)
    state = read_state(robot)
    session = session_for(robot)
    result = {"ok": True, "robot": robot,
              "daemon": dict(state or {}, alive=daemon_alive(state)) if state else None}
    try:
        result["session"] = session.status() if daemon_alive(state) else None
    except RobotError as error:
        result["session"] = {"error": str(error)}
    try:
        result["device"] = session.device_state()
    except RobotError as error:
        result["device"] = {"error": str(error)}
    return _out(result)


def cmd_observe(args):
    session = session_for(pick_robot(args))
    obs = session.observe(after=args.after, wait=args.wait, save_dir=args.dir,
                          cameras=() if args.no_images else CAMERAS)
    return _out({"ok": True, **summarize_obs(obs)})


def cmd_observe_depth(args):
    session = session_for(pick_robot(args))
    frame, png = session.observe_depth(args.camera)
    if args.output is not None:
        try:
            args.output.write_bytes(png)
        except OSError as error:
            raise RobotError(0, f"cannot write {args.output}: {error.strerror}") from None
        frame["path"] = str(args.output)
    return _out(frame)


def _load_json(text, what):
    try:
        return json.loads(text)
    except ValueError as error:
        raise RobotError(0, f"{what} is not valid JSON: {error}") from None


def _action_result(result):
    action = result.get("action")
    ok = action is None or action["state"] == "completed"
    return _out({"ok": ok, "submitted": result["submitted"], "action": action,
                 "obs": summarize_obs(result.get("obs"))}, 0 if ok else 1)


def cmd_move(args):
    session = session_for(pick_robot(args))
    if args.arm.lstrip().startswith("{"):
        waypoint = _load_json(args.arm, "move argument")
    else:
        if args.arm not in ("left", "right"):
            raise RobotError(0, "move needs 'left', 'right' or a JSON waypoint")
        target = {}
        pose = _load_json(args.pose, "--pose") if args.pose else None
        if any(v is not None for v in (args.dx, args.dy, args.dz)):
            if pose is None:
                commanded = session.status().get("commanded")
                if not commanded:
                    raise RobotError(0, "no commanded target yet")
                pose = list(commanded[args.arm]["pose"])
            pose = [pose[0] + (args.dx or 0.0), pose[1] + (args.dy or 0.0), pose[2] + (args.dz or 0.0)] + pose[3:]
        if pose is not None:
            target["pose"] = pose
        if args.gripper is not None:
            target["gripper"] = args.gripper
        if not target:
            raise RobotError(0, "move needs --pose, --dx/--dy/--dz and/or --gripper")
        waypoint = {args.arm: target}
    if args.duration is not None:
        waypoint["duration_s"] = args.duration
    result = session.act([waypoint], hz=args.hz, wait=not args.no_wait, timeout=args.timeout, id=args.id,
                         replace=args.replace, save_dir=args.dir)
    return _action_result(result)


def cmd_act(args):
    session = session_for(pick_robot(args))
    if args.file:
        text = sys.stdin.read() if args.file == "-" else Path(args.file).read_text()
    elif args.json == "-":
        text = sys.stdin.read()
    elif args.json:
        text = args.json
    else:
        raise RobotError(0, "act needs a JSON argument, '-' (stdin) or -f FILE")
    payload = _load_json(text, "act argument")
    hz, action_id, replace = args.hz, args.id, args.replace
    if isinstance(payload, dict) and "waypoints" in payload:
        waypoints = payload["waypoints"]
        hz = hz if hz is not None else payload.get("hz")
        action_id = action_id or payload.get("id")
        replace = replace or bool(payload.get("replace"))
    elif isinstance(payload, dict):
        waypoints = [payload]
    else:
        waypoints = payload
    result = session.act(waypoints, hz=hz, wait=not args.no_wait, timeout=args.timeout, id=action_id,
                         replace=replace, save_dir=args.dir)
    return _action_result(result)


def cmd_cancel(args):
    return _out(session_for(pick_robot(args)).cancel())


def cmd_finish(args):
    return _end_command(args, wait_s=args.wait, drain=args.drain)


def cmd_reset(args):
    robot = args.robot_name
    state = read_state(robot) or {}
    session = AgentSession(robot, owner=state.get("owner"))   # the reset uses its own owner; no heartbeat needed
    bridge_url = session.bridge_url
    live = daemon_alive(state)
    own = (state.get("owner"),) if state.get("owner") else ()
    session.reset_precheck(bridge_url, own_owners=own)   # refuse before ending anything
    ended = None
    if live:
        ended = end_daemon_session(robot, reason="reset requested")
    summary = session.reset(wait_s=args.wait, ended_session=ended)
    return _out(summary, 0 if summary["ok"] else 1)


def emergency_stop(robot, state, session=None):
    """Report the immediate device stop separately from any session cleanup."""
    if session is not None:
        reply = session.stop()
        exit_info = daemon_exit(robot, state)
        cleanup = end_result({**(reply.get("ended") or {}), **exit_info})
        stopped = reply.get("stop_sent") is True
        error = None if stopped else reply.get("stop_error") or "immediate stop unconfirmed"
        if not cleanup["ok"]:
            error = error or f"session cleanup failed: {cleanup['error']}"
        return {"ok": stopped and cleanup["ok"], "stop_sent": stopped, "error": error,
                "bridge_url": reply.get("bridge_url"), "session_ended": cleanup["session_ended"],
                "cleanup_ok": cleanup["ok"], "cleanup_error": cleanup.get("error"), **exit_info}
    session = AgentSession(robot)
    ack = session.bridge("POST", "/stop", {"owner": state.get("owner") or uuid.uuid4().hex,
                                           "command_seq": command_seq()}, timeout=5.0)
    require_ack(ack, "/stop")
    return {"ok": True, "stop_sent": True, "bridge_url": session.bridge_url,
            "note": "no live session daemon; device acknowledged /stop"}


def cmd_stop(args):
    robot = pick_robot(args)
    state = read_state(robot) or {}
    reply = emergency_stop(robot, state, session_for(robot) if daemon_alive(state) else None)
    return _out({**reply, "robot": robot, "state": read_state(robot)}, 0 if reply["ok"] else 1)


# -- argument parsing --------------------------------------------------------------------------------------
def parser():
    root = argparse.ArgumentParser(prog="python3 -m robot", description=__doc__.splitlines()[0])
    sub = root.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--robot", help="station name (default: the only live session)")

    def daemon_options(p):
        p.add_argument("--idle-timeout", type=float, default=0.0,
                       help="end the session after this many seconds without agent calls (default 0 = never)")
        p.add_argument("--obs-hz", type=float, default=2.0, help="snapshot rate (/state + /preview, default 2)")
        p.add_argument("--state-hz", type=float, default=5.0, help="/state poll rate (default 5)")

    session = sub.add_parser("session", help="start/stop the session daemon")
    session_sub = session.add_subparsers(dest="session_command", required=True)
    start = session_sub.add_parser("start")
    start.add_argument("robot_name")
    start.add_argument("instruction")
    daemon_options(start)
    start.add_argument("--start-timeout", type=float, default=30.0)
    session_sub.add_parser("stop", parents=[common])

    daemon = sub.add_parser("_daemon")
    daemon.add_argument("robot")
    daemon.add_argument("instruction")
    daemon_options(daemon)

    sub.add_parser("status", parents=[common])
    observe = sub.add_parser("observe", parents=[common])
    observe.add_argument("--after", type=int)
    observe.add_argument("--wait", type=float, default=5.0)
    observe.add_argument("--dir", help="copy the JPEGs here (default: the daemon's .runtime/obs/<robot>)")
    observe.add_argument("--no-images", action="store_true")
    depth = sub.add_parser("observe-depth", parents=[common], help="read a camera's latest depth frame")
    depth.add_argument("--camera", choices=CAMERAS, default="cam_head")
    depth.add_argument("--output", type=Path, help="save the original 16-bit PNG in millimetres")

    def action_options(p):
        p.add_argument("--hz", type=float)
        p.add_argument("--no-wait", action="store_true")
        p.add_argument("--timeout", type=float)
        p.add_argument("--id")
        p.add_argument("--replace", action="store_true", help="drop queued actions first")
        p.add_argument("--dir", help="copy the post-action JPEGs here")

    move = sub.add_parser("move", parents=[common], help="one waypoint for one arm")
    move.add_argument("arm", help="left | right | a JSON waypoint")
    move.add_argument("--pose", help="JSON TCP pose [x,y,z,qw,qx,qy,qz] in that arm's base frame")
    move.add_argument("--dx", type=float)
    move.add_argument("--dy", type=float)
    move.add_argument("--dz", type=float)
    move.add_argument("--gripper", type=float, help="0 closed .. 1 open")
    move.add_argument("--duration", type=float)
    action_options(move)

    act = sub.add_parser("act", parents=[common], help="JSON waypoints")
    act.add_argument("json", nargs="?")
    act.add_argument("-f", "--file")
    action_options(act)

    sub.add_parser("cancel", parents=[common])
    finish = sub.add_parser("finish", parents=[common])
    finish.add_argument("--drain", action="store_true", help="finish after the queued actions play")
    finish.add_argument("--wait", type=float, default=20.0)
    sub.add_parser("stop", parents=[common], help="emergency stop through the console bridge")
    reset = sub.add_parser("reset", help="native reset of both arms + grippers to zero, then idle (POST /reset, "
                                         "/stop) through the configured backend")
    reset.add_argument("robot_name")
    reset.add_argument("--wait", type=float, default=120.0, help="seconds to wait for the reset (default 120)")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "_daemon":
            return run_daemon(args)
        if args.command == "session":
            return session_start(args) if args.session_command == "start" else session_stop(args)
        handler = {"status": cmd_status, "observe": cmd_observe, "observe-depth": cmd_observe_depth,
                   "move": cmd_move, "act": cmd_act,
                   "cancel": cmd_cancel, "finish": cmd_finish, "stop": cmd_stop, "reset": cmd_reset}[args.command]
        return handler(args)
    except RobotError as error:
        return _out({"ok": False, "error": str(error), **({"error_code": error.code} if error.code else {})}, 1)


if __name__ == "__main__":
    sys.exit(main())
