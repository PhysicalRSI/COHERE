"""Request an in-session reset of both arms to the joint origin with open grippers.

A reset cancels device actions and may release held objects. A dry run only
returns the initial joint readings. The session remains open.
"""
import argparse
import sys
import time
from pathlib import Path

if __package__ in (None, ""):                       # run as a script: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import _common  # noqa: E402

DEFAULT_TIMEOUT_S, MAX_TIMEOUT_S = 60.0, 300.0
SPEC = {"name": "reset", "version": 1, "tier": "primitive", "origin": "seed", "moves_robot": True,
        "description": (
            "Reset both arms to zero joints with open grippers inside the current session. "
            "This cancels device actions and can release held objects. Guard refusals are returned unchanged."),
        "params": {"type": "object", "required": [], "additionalProperties": False, "properties": {
            "robot": _common.MOVE_PARAMS["robot"],
            "timeout_s": {"type": "number", "exclusiveMinimum": 0, "maximum": MAX_TIMEOUT_S,
                          "default": DEFAULT_TIMEOUT_S, "description": "max seconds to wait for the device's reset"},
            "dry_run": {"type": "boolean", "default": False,
                        "description": "only report the current joints the reset would start from; nothing is "
                                       "cancelled or sent"}}}}


def run(*, robot=None, timeout_s=None, dry_run=False):
    """Reset both arms to the zero pose inside the session. -> result dict (never raises; logged)."""
    started = time.monotonic()
    result = _common.blank_result(SPEC, robot=robot, dry_run=bool(dry_run))
    try:
        timeout_s = DEFAULT_TIMEOUT_S if timeout_s is None else _common.number(timeout_s, "timeout_s")
        if not 0 < timeout_s <= MAX_TIMEOUT_S:
            raise _common.SkillError(f"timeout_s must be > 0 and <= {MAX_TIMEOUT_S:g} s")
        result["input"] = {"timeout_s": timeout_s}
        robot = result["robot"] = _common.pick_robot(robot)
        state = _common.read_state(robot)
        if not _common.daemon_alive(state):
            raise _common.SkillError(f"{robot} has no live session daemon", "NO_SESSION")
        reply = _common.attach(robot, state).reset_arms(timeout_s=timeout_s, dry_run=bool(dry_run))
        start = reply.get("start") or {}
        result["reference"] = {"source": start.get("joints_from"), "joints": start.get("joints")}
        result["target"] = {"joints": {side: [0.0] * 6 for side in _common.SIDES}}
        if dry_run:
            result["ok"] = True
            return result
        result["action"] = {k: reply.get(k) for k in ("outcome", "duration_s", "cancelled", "interrupted", "message",
                                                       "events", "error")}
        result["measured_after"] = reply.get("arms")
        result["achieved"] = {"max_abs_joint_rad": reply.get("max_abs_joint_rad")}
        if not reply.get("ok"):
            result["error"] = reply.get("error") or f"reset {reply.get('outcome') or 'failed'}"
            code = reply.get("error_code")
            result["error_code"] = (_common.ended_code(reply.get("session_ended")) if not reply.get("active")
                                    else code if code in _common.ERROR_CODES
                                    else "TIMEOUT" if reply.get("outcome") == "timeout" else "DAEMON_ERROR")
        result["ok"] = bool(reply.get("ok"))
        return result
    except _common.SkillError as error:
        result["error"], result["error_code"] = str(error), error.code
        return result
    except _common.RobotError as error:
        result["error"], result["error_code"] = _common.robot_error_message(error), _common.robot_error_code(error)
        return result
    except Exception as error:          # a skill never raises: report the unexpected as a failed run
        result["error"] = f"internal error: {type(error).__name__}: {error}"
        result["error_code"] = "DAEMON_ERROR"
        return result
    finally:
        result["duration_s"] = round(time.monotonic() - started, 3)
        _common.log_run(result)


def main(argv=None):
    parser = _common._Parser(prog="python3 tools/reset.py", description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--robot", help="station name (default: the only robot with a live session daemon)")
    parser.add_argument("--timeout", type=float, help=f"seconds to wait for the reset (default {DEFAULT_TIMEOUT_S:g})")
    parser.add_argument("--dry-run", action="store_true", help="only report the current joints; send nothing")
    parser.add_argument("--spec", action="store_true", help="print the SPEC JSON and exit")
    return _common.cli(SPEC, parser, lambda a: run(robot=a.robot, timeout_s=a.timeout, dry_run=a.dry_run), argv)


if __name__ == "__main__":
    sys.exit(main())
