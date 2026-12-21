"""Run build, solve and judge with a shared S1 executor.

A and B use independent planning sessions. A writer and reviewer operate
on a separate copy of the library while the next episode runs. Approved
changes land between episodes and are synchronized through the fleet.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import itertools
import dataclasses
import json
import os
from pathlib import Path
import re
import secrets
from string import Template
import sys
import threading
import time

from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient, HookMatcher, ResultMessage,
                              TextBlock, ToolUseBlock)

from . import context, ctl, decisions, fleet, library, profile, recommend
from .bus import Bus, cost_delta, session_cost, sum_cost
from .hooks import (BWRAP, CARDS, COMPACT, QUIET, REVIEW, REVIEWER, S1, S2_SKILL, SOLVE, STOP_CODES,
                    WRITER, Gate, Logger, compact_session, fixed_tools)
from .prompts import read_prompt

REPO = library.REPO
# Remove the proxy only when a worker starts. Fleet preflight must leave worker environments intact.
CODEX_PROXY = os.environ.get("COHERE_CODEX_PROXY")
# The run's key of its action queue (tool_server/action_queue.serve): S1's code moves only its own run's robot.  In S1's
# CLI environment only -- its tools server and Bash sandbox inherit it --, never an argv: another run's sandbox
# sees every command line (--mcp-config, bwrap's), not another process's environment.
QUEUE_KEY = secrets.token_hex(16)
sys.path.insert(0, str(REPO))
from robot.__main__ import pid_alive  # noqa: E402
from robot.client import RobotError  # noqa: E402
from tool_server import lookup  # noqa: E402
from tools import _common  # noqa: E402

PACKAGE = Path(__file__).resolve().parent
PROMPTS = PACKAGE / "prompts" / "coevolve"
MANUALS = PACKAGE / "manuals"         # <backend>.md: how a role calls tools there (Orchestrator.manual)
ROLE_TAG = re.compile(r"(\s*)- \[([^\]]*)\] ")  # a manual line for some roles only: "- [S1] " / "- [A, B] ", indented too
CHECKBOX = (" ", "x", "X")                       # "- [ ] " / "- [x] ": a markdown checkbox, not a role tag
GRACE_S = 15.0                       # quiet time after a turn before the phase is re-evaluated
HOLD_CODE = "ACCOUNT_HOLD"
STOPPED = {"EMERGENCY_STOP": "an agent stopped the robot and ended the session",      # on_stop: what a code means
           "TAKEN_OVER": "a human took the robot over",
           "SESSION_ENDED": "the robot session ended: finished by a human, or the robot / its device disconnected",
           "NO_SESSION": "no robot session (its daemon is gone): finished by a human, or the robot / its device "
                         "disconnected"}
STOPPED_SESSION = ("SESSION_ENDED", "NO_SESSION")
OUT_OF_QUOTA = "out of quota"         # a phase's error: its backend's quota ran out (the phase ends on it)
SYSTEM_PROMPTS = {"A.s2": "a_system2", "B.s2": "b_system2", S1: "system1", WRITER: "writer", REVIEWER: "reviewer"}
# Example prompts
DEFAULTS = {                         # used while coevolve/prompts/coevolve/<name>.md does not exist
    "build": "Episode $episode · Build phase: follow Phase 1 of your workflow, then call phase_done. $time_limit",
    "solve": "Episode $episode · Solve phase. Task:\n$task\n\nFollow your workflow: complete the task through S1, then "
             "call phase_done. $time_limit",
    "judge": "Episode $episode · Judge phase: B has finished. Follow Phase 2 of your workflow.\n\nB's own summary "
             "(untrusted: verify by observing): $claim",
    "write": "Cycle $cycle · New rounds of S1's work since your last cycle:\n$rounds\n\n$usage\n\n${feedback}"
             "Follow your workflow and call phase_done.",
    "review": "Review the writer's change from cycle $cycle. The rounds it is based on, with their traces:\n$rounds\n\n"
              "Diff: $patch. Working copy: $work. Tool registration: $check. Writer summary: $summary\n\n"
              "Follow your workflow and call phase_done.",
    "nudge": "This phase is still open. Report its status with $tool.",
    "goal_nudge": "[goal] The goal is still open. Report its status with done.",
}


def summarize(instructions):
    """S1's work per goal (profile.episode ``instructions``) in sum: history's "s1", the writer's trace."""
    total, moving = sum(w["s"] for w in instructions), sum(w["moving_s"] for w in instructions)
    return {"n": len(instructions), "avg_s": round(total / len(instructions), 1),
            "max_s": round(max(w["s"] for w in instructions), 1), "total_s": round(total, 1),
            "moving_s": round(moving, 1), "pause_s": round(total - moving, 1),
            "longest_pause_s": round(max(w["longest_pause_s"] for w in instructions), 1)} if instructions else None


def out_of_quota(msg, backend="claude"):
    """Recognize explicit rate-limit responses without inspecting model text."""
    return isinstance(msg, ResultMessage) and msg.is_error and msg.api_error_status == 429


def account_hold(msg):
    """Stop on an explicit access denial."""
    if isinstance(msg, ResultMessage) and msg.is_error and msg.api_error_status == 403:
        return "HTTP 403"
    return None


def transcript(root, sid):
    """Where the Claude CLI keeps session ``sid`` of a run whose cwd is ``root``."""
    return library.transcripts(root) / f"{sid}.jsonl"


def load_config(path=None):
    config = json.loads(Path(path or PACKAGE / "config.json").read_text())
    config["tools_python"] = config.get("tools_python") or sys.executable
    return config


def run_config(args):
    """run: config.json (or --config) with --system2 / --system1, --backend (A.s2, B.s2 and S1 only),
    --<role>-backend and --codex-model."""
    config = load_config(args.config)
    for key in ("system2", "system1"):
        config["models"][key] = getattr(args, key) or config["models"][key]
    backends = config.setdefault("backends", {})
    for role, flag in (("A.s2", "a_backend"), ("B.s2", "b_backend"), (S1, "s1_backend"), (WRITER, "writer_backend"),
                       (REVIEWER, "reviewer_backend"), (recommend.ROLE, "recommender_backend")):
        every = args.backend if role in ("A.s2", "B.s2", S1) else None
        backends[role] = getattr(args, flag, None) or every or backends.get(role, "claude")
        allowed = ("claude", "codex", "agy") if role in (WRITER, REVIEWER) else ("claude", "codex")
        if backends[role] not in allowed:
            raise SystemExit(f"{role}: unsupported backend {backends[role]!r}, choose from {', '.join(allowed)}")
        if backends[role] == "agy" and config.get("effort", {}).get(role):
            raise SystemExit(f"effort.{role} is unsupported by AGY")
    if args.codex_model:
        config.setdefault("codex", {})["model"] = args.codex_model
    validate_backends(config)
    return config


def validate_backends(config):
    """Check limits and local model availability before attaching to a device or launching Fleet workers."""
    active = dict(config["backends"])
    if not config.get("recommender"):
        active.pop(recommend.ROLE, None)
    limits = {"system1": S1, "build": "A.s2", "solve": "B.s2", "judge": "A.s2", "write": WRITER, "review": REVIEWER}
    for name, role in limits.items():
        section = config[name] if name == "system1" else config["phases"][name]
        if section.get("budget_usd") is not None and active[role] != "claude":
            raise SystemExit(f"{name}.budget_usd requires Claude, {role} uses {active[role]}")
    if config.get("run_budget_usd") is not None and any(backend != "claude" for backend in active.values()):
        raise SystemExit("run_budget_usd requires Claude for every enabled role")
    if "codex" in active.values():
        from .codex import catalog_models
        try:
            known = {m["slug"] for m in catalog_models()}
        except RuntimeError as error:
            raise SystemExit(str(error)) from None
        models = [(config.get("codex") or {}).get("model")]
        if active.get(recommend.ROLE) == "codex":
            models.append(config["recommender"].get("codex_model"))
        for model in models:
            if model and model not in known:
                raise SystemExit(f"Codex model {model!r} missing from models_cache.json")


def prompt(prompts, name, **values):
    """Read the role or phase template on each invocation."""
    path = Path(prompts) / f"{name}.md"
    text = read_prompt(path) if path.is_file() or name not in DEFAULTS else DEFAULTS[name]
    if name in ("build", SOLVE):
        minutes = values.get("minutes")
        if minutes is None:
            values["time_limit"] = "No time limit."
        else:
            values["time_limit"] = f"This phase ends after {minutes} min."
            if name == SOLVE:
                values["time_limit"] += " S1's reports show elapsed time."
    if name == SOLVE and "task" in values:
        template = Template(text.strip())
        message = template.safe_substitute(**values)
        return message if "task" in template.get_identifiers() else f"{message}\n\nTask:\n{values['task']}"
    return Template(text).safe_substitute(**values).strip()


def read_tasks(path, robot):
    """Read a nonempty task list once. Task numbers are one-based and preserve input order."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise SystemExit(f"invalid task file {path}: {error}") from None
    tasks = data.get(robot) if isinstance(data, dict) else None
    if not isinstance(tasks, list) or not tasks or not all(isinstance(t, str) and t.strip() for t in tasks):
        raise SystemExit(f"{path}: expected a nonempty list of nonblank strings for {robot}")
    return tasks


def prepare_env(proxy):
    """Drop the parent Claude Code session's variables; route the CLI through ``proxy`` (config; null: none) unless HTTPS_PROXY is set."""
    for key in list(os.environ):
        if key in ("CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT", "AI_AGENT") or key.startswith("CLAUDE_CODE_"):
            del os.environ[key]
    if proxy and not (os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")):
        for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            os.environ[key] = proxy
    for key in ("NO_PROXY", "no_proxy"):
        os.environ.setdefault(key, "127.0.0.1,localhost")


def compact(value, limit=600):
    """A JSON-able, trimmed copy of an SDK message (images and long strings cut) for messages.jsonl."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = {"type": type(value).__name__, **{k: v for k, v in dataclasses.asdict(value).items()
                                                  if v not in (None, [], {}, "")}}
    if isinstance(value, dict):
        if value.get("type") == "image":
            return {"type": "image"}
        return {k: compact(v, limit) for k, v in value.items() if k not in ("signature", "thinking")}
    if isinstance(value, (list, tuple)):
        return [compact(v, limit) for v in value]
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + f"...[{len(value)} chars]"
    return value if isinstance(value, (int, float, bool, type(None), str)) else str(value)


def recorded_cost(amount, digits=4):
    return None if amount is None else round(amount, digits)


def display_cost(amount):
    return "cost unknown" if amount is None else f"${amount:.3f}"


def session_budget(previous, limit):
    if limit is None:
        return None
    if previous is None:
        raise SystemExit("cannot enforce budget_usd when the previous session cost is unknown")
    return previous + limit


class PhaseTracker:
    """When is a phase over?  ``feed(s2 message, s1_busy)`` / ``check(s1_busy)`` -> None | "done" | "nudge" | "fail".
    Done = the ctl tool was called, S1 is idle (no goal open, no turn running) and the s2 turn ended."""

    def __init__(self, max_nudges=2):
        self.idle, self.ctl, self.nudges, self.max_nudges = False, None, 0, max_nudges
        self.session_id, self.cost, self.error = None, 0.0, None

    def delivered(self):
        self.idle = False                     # S1's outcome started another S2 turn

    def feed(self, msg, s1_busy=False):
        if isinstance(msg, AssistantMessage):
            self.idle = False
        elif isinstance(msg, ResultMessage):
            self.idle = True
            self.session_id = msg.session_id or self.session_id
            self.cost = session_cost(self.cost, msg.total_cost_usd)
            if msg.is_error or msg.subtype != "success":
                self.error = f"{msg.subtype}" + (f" (HTTP {msg.api_error_status})" if msg.api_error_status else "")
            return self.check(s1_busy)
        return None

    def check(self, s1_busy=False):
        if s1_busy or not self.idle:
            return None
        if self.ctl is not None:
            return "done"
        if self.error or self.nudges >= self.max_nudges:
            return "fail"
        self.nudges, self.idle = self.nudges + 1, False
        return "nudge"


class Orchestrator:
    fleet = None                           # the fleet whose robot worktree the root is (library.fleet_of)
    s1_lost = None                         # S1 disconnected, could not reconnect or exhausted its budget or quota
    writer = None                          # coevolve: the writer / reviewer cycles (writer.Writer)
    recommender = None                     # S1's (recommend.Recommender; config recommender, null: none)
    cwds = {}                              # a lane's (``lane``): {role: its sessions' working directory}
    bus = None                             # the episode's (bus.Bus)
    s1_tokens = 0                          # S1's tokens in this process (``tokens``): a phase's are its difference

    def __init__(self, config, root, robot, episodes=1, yes=False, *, tasks):
        self.config, self.episodes, self.yes = config, episodes, yes
        self.root = Path(root).resolve()
        library.require_clean(self.root)
        self.choices = dict(enumerate(tasks, 1))
        if not self.choices or not all(isinstance(t, str) and t.strip() for t in self.choices.values()):
            raise ValueError("tasks must be nonempty strings")
        try:
            self.robot = _common.pick_robot(robot)
        except _common.SkillError as error:
            raise SystemExit(f"{error}") from None
        self.tools_env = {"COHERE_TOOLS_ROOT": str(self.root),     # the server's skills: <root>/tools
                          "COHERE_RUNTIME_DIR": os.environ.get("COHERE_RUNTIME_DIR") or str(REPO / ".runtime"),
                          "COHERE_ROBOT": self.robot,              # a tool called without robot: this run's, never
                                                                # another robot's live daemon (_common.pick_robot)
                          "COHERE_TOOLS_HIDE": "finish_session",   # a human's tool: the gate refuses it every time
                          "PYTHONPATH": ""}
        if os.environ.get("COHERE_BACKENDS_FILE") or os.environ.get("COHERE_BACKEND_JSON"):
            from robot.backend import backend_config
            self.tools_env["COHERE_BACKEND_JSON"] = json.dumps({self.robot: backend_config(self.robot)})
        self.fleet = library.fleet_of(self.root)
        if self.fleet and self.root.name != self.robot:
            raise SystemExit(f"{self.root} is {self.root.name}'s worktree in fleet {self.fleet.name}, not {self.robot}'s")
        self.gate = Gate(self.root, robot=self.robot, fleet=self.fleet)
        self.gate.python = config["tools_python"]
        self.logger = self.bus = self.events = self.queue_dir = None
        self.phases, self.out = [], {}     # the episode's phase records (phases.json) and history fields
        self.reports_on_the_way = 0        # queue reports in the event queue, not yet handled
        self.session, self.halt, self.spent = None, None, 0.0
        self.s1_live = None                # [S1 client, its reader] of the episode (maybe_clear_s1 swaps them)
        store = self.root / "logs/sessions.json"   # {role: {"id", "cost"}}: one session per role for the whole run
        self.sessions = json.loads(store.read_text()) if store.exists() else {}
        self.session_cost = {s["id"]: s["cost"] for s in self.sessions.values()}   # cumulative (the CLI's on resume)
        self.thread_tokens = dict.fromkeys(s["id"] for s in self.sessions.values())   # ``tokens``
        self._ping_stop = threading.Event()
        from .writer import Writer
        self.writer = Writer(self)
        if config.get("recommender"):                  # its session too: with the run's, resumed every episode
            role = recommend.ROLE
            kept = self.sessions.get(self.key(role)) or {}
            codex = (config.get("codex") or {}) if self.backend(role) == "codex" else None
            self.recommender = recommend.Recommender(config["recommender"], self.check_hold, kept.get("id"),
                                                     kept.get("cost", 0.0), lambda *session: self.keep(role, *session),
                                                     self.held, codex=codex)
        self.hints = set()                 # recommendations on S1's failed tool calls in flight (tool_failed)

    def backend(self, role):
        return (self.config.get("backends") or {}).get(role, "claude")

    def key(self, role):
        """The role's entry in logs/sessions.json: another backend's session under "<role>@<backend>" (a Codex thread:
        "<role>@codex"), so switching a role's backend never resumes the other backend's session."""
        return role if self.backend(role) == "claude" else f"{role}@{self.backend(role)}"

    def client(self, role, options):
        """The role's session client: ClaudeSDKClient, CodexClient, or AgyClient (config "backends"; the writer's /
        reviewer's only: the in-process ctl server is all it takes, its confinement comes from the gate's root and
        records -- a lane's: the writer's copy, the run's root)."""
        backend = self.backend(role)
        if backend == "codex":
            from .codex import CodexClient
            return CodexClient(options, self.gate, self.logger, role, self.config)
        if backend == "agy":
            from .agy import AgyClient
            return AgyClient(options, self.gate, self.logger, role, self.config)
        if backend != "claude":
            raise ValueError(f"{role}: unknown backend {backend!r} (config backends)")
        return ClaudeSDKClient(options)

    def cwd(self, role):
        """The role's sessions' working directory: the root, or its lane's (the writer's copy, the reviewer's own)."""
        return self.cwds.get(role, self.root)

    def resume_id(self, role):
        """The role's run session to resume, or None (first phase of the run, or its transcript is gone; a Codex
        thread or agy session that is gone is replaced when its client connects)."""
        sid = (self.sessions.get(self.key(role)) or {}).get("id")
        if sid and self.backend(role) == "claude" and not transcript(self.cwd(role), sid).exists():
            print(f"  [{role}] session {sid} has no transcript any more: starting a new one")
            return None
        return sid

    async def maybe_compact(self):
        """Every ``compact_every`` finished episodes (config; counted in logs/history.jsonl, so also across restarts),
        before the next episode starts: /compact each role's run session (the recommender's at its prepare, on the
        episode's prompt).  -> the compaction records."""
        every, roles = self.config.get("compact_every"), ("A.s2", "B.s2", S1)
        marker = self.root / "logs/compacted.json"
        done = len(library.history(self.root))
        last = json.loads(marker.read_text()).get("after_episodes", 0) if marker.exists() else 0
        if not every or done - last < every:
            return []
        records = [record for record in await asyncio.gather(*map(self.compact, roles)) if record]   # side by side
        marker.write_text(json.dumps({"after_episodes": done}) + "\n")
        if self.recommender:                               # at its prepare: on the episode's new prompt
            self.recommender.due = True
        return records

    async def compact(self, role):
        """``/compact`` the role's run session: same session, its history replaced by a summary.  -> record or None."""
        sid = self.resume_id(role)
        if not sid or self.held():                         # an account hold: no model call (another 403)
            return None
        started, base, results, info, error = time.monotonic(), self.session_cost.get(sid, 0.0), [], None, None
        client = self.client(role, self.options(role, COMPACT, {}, None, 1, sid, compacting=True))
        try:
            await client.connect()
            info, error = await compact_session(client, results.append)
        except Exception as failure:                          # noqa: BLE001 -- the session simply stays long
            error = f"{type(failure).__name__}: {failure}"
        finally:
            await self.close(client, None)
        cost = base if results else None
        for msg in results:
            self.check_hold(msg)
            cost = session_cost(cost, msg.total_cost_usd)
        tokens = sum(map(self.tokens, results))
        sid = getattr(client, "thread", None) or sid          # Codex: connect() may clear into a new thread
        self.keep(role, sid, cost)
        return {**self.compacted(role, sid, info, error, cost_delta(cost, base), round(time.monotonic() - started, 1)),
                "tokens": tokens}

    def add_cost(self, amount):
        self.spent = sum_cost(self.spent, amount)

    def budget_reached(self):
        limit = self.config.get("run_budget_usd")
        return limit is not None and (self.spent is None or self.spent >= limit)

    def compacted(self, role, sid, info, error, cost, duration_s):
        """A /compact's record (phases.json), its cost spent."""
        self.add_cost(cost)
        tokens = f"{info.get('pre_tokens')} -> {info.get('post_tokens')} tokens" if info else "no compact boundary"
        print(f"  [compact] {role} {(sid or '')[:8]}: {tokens}, {display_cost(cost)}" + (f", error {error}" if error else ""))
        return dict(phase="compact", role=role, status="failed" if error or not info else "ok", error=error,
                    result=info, summary=tokens, cost=recorded_cost(cost), s2_cost=recorded_cost(cost), s1_cost=0.0,
                    duration_s=duration_s, session_id=sid, s1_session_id=None)

    def log_compacted(self, records):
        """Compaction records into the episode's (round's) phases.json and each role's messages.jsonl."""
        self.phases.extend(records)
        for rec in records:
            self.logger.message(rec["role"], {"compacted": rec["summary"], "cost": rec.get("cost"),
                                              "status": rec.get("status")})

    def keep(self, role, sid, cost):
        """Remember the role's run session and its cumulative cost (also in logs/sessions.json)."""
        if not sid:
            return
        self.session_cost[sid] = cost
        self.sessions[self.key(role)] = {"id": sid, "cost": recorded_cost(cost, 6)}
        library.write_atomic(self.root / "logs/sessions.json", json.dumps(self.sessions, indent=1) + "\n")

    def tokens(self, msg):
        """A ResultMessage's tokens (input, cached too, and output): a Codex thread's usage is its running total (the
        last one per thread: ``thread_tokens``; None: a thread resumed from logs/sessions.json, whose first turn here
        counts its last request only), the Claude CLI's the turn's own."""
        usage = msg.usage or {}
        if "total" not in usage:
            return sum(v for k, v in usage.items() if k.endswith("_tokens") and isinstance(v, int))
        total, known = (usage["total"] or {}).get("totalTokens") or 0, self.thread_tokens.get(msg.session_id, 0)
        self.thread_tokens[msg.session_id] = total
        return ((usage.get("last") or {}).get("totalTokens") or 0) if known is None else max(total - known, 0)

    # -- robot session (never started, finished or reset here) ----------------------------------------------
    def attach(self):
        state = _common.read_state(self.robot)
        if not _common.daemon_alive(state):
            raise SystemExit(f"{self.robot} has no live session daemon. Start one first:\n"
                             f"  python3 -m robot session start {self.robot} \"<instruction>\"")
        self.session = _common.attach(self.robot, state)
        self.gate.token = getattr(self.session, "token_file", None)     # S1's sandbox shows this token only
        return self.session.status()

    def cancel_motion(self):
        try:                                               # S1's action queue: stop it, drop what waits
            if json.loads((self.queue_dir / "state.json").read_text()).get("busy"):
                (self.queue_dir / "stop.request").write_text("stopped by the orchestrator (phase end)")
        except (OSError, ValueError, TypeError):
            pass
        try:
            if self.session is not None:
                self.session.cancel()
                print("  [robot] queued motion cancelled")
        except (RobotError, OSError) as error:
            print(f"  [robot] cancel failed: {error}")

    def on_stop(self, code):
        """The robot is gone for this run (``code``: hooks.STOP_CODES or EMERGENCY_STOP): the loop stops.  A session
        that ended: why, as its daemon recorded it (robot/__main__.py's state file), when it did already."""
        if not self.halt:
            self.halt = code
            state = (_common.read_state(getattr(self, "robot", None)) or {}) if code in STOPPED_SESSION else {}
            print(f"  [robot] {code}: stopping the loop ({STOPPED.get(code, 'the robot session is gone')})" + (
                f"; its daemon: {state['reason']} ({state.get('end_kind')})" if state.get("reason") else ""))

    def held(self):
        """An account verification hold stopped the run (on_hold): nothing more may call the model."""
        return (getattr(self, "halt", None) or "").startswith(HOLD_CODE)

    def on_hold(self, text):
        if not self.halt:
            self.halt = f"{HOLD_CODE}: {text}"
            print(f"  [backend] stopping on access denial: {self.halt}")

    def _ping(self):
        """Keep the daemon's idle dead-man switch from ending the session while agents think."""
        while not self._ping_stop.wait(self.config["ping_s"]):
            try:
                if not self.session.status().get("active"):
                    self.on_stop("SESSION_ENDED")
            except (RobotError, OSError):
                if not _common.daemon_alive(_common.read_state(self.robot)):
                    self.on_stop("NO_SESSION")

    # -- sessions --------------------------------------------------------------------------------------------
    def system_prompt(self, role):
        """Compose the role prompt, backend manual and current library for this phase."""
        skills, python = self.root / library.SKILLS, self.config["tools_python"]
        lines = [f"- Robot for this run: {self.robot}. Robot tools use it automatically."]
        if role in (WRITER, REVIEWER):
            lines = self.side_lines(role)
        elif role != S1:                                     # S1's cards: the "## Skill cards" header below
            lines.append(f"- Your skill file: {skills / S2_SKILL} (in full below; read-only, kept up to date between "
                         f"episodes; a picture `images/...` is in {skills}/images/).")
        if role in (S1, "A.s2", "B.s2") and "listen" in fixed_tools(self.robot):
            lines.append("- The listen tool is available for this backend.")
        if role == S1:                                       # in the sandbox $COHERE_ROBOT is the default robot
            lines.append(f"- Running code: Bash starts in {self.root}; Python is "
                         + (f"`$COHERE_PYTHON` ({python}; " if BWRAP else f"{python} (")
                         + "Pillow, numpy, opencv, scipy, trimesh)"
                         + ("." if BWRAP else f"; pass only {self.robot} to --robot."))
            lines.append("- Files: tools/ and skills/ are read-only for you; put temporary scripts, crops, and plots "
                         "in tools/.scratch/" + (" (Bash runs in a sandbox where only tools/.scratch/ is writable; /tmp "
                                              "lasts only for a single command)" if BWRAP else "") + ".")
            lines.append(f"- Tool manual: {self.root}/tools/tools.md (Part 1a: using the tools; Part 2: the evolved "
                         "tools).")
        role_prompt = self.prompt(SYSTEM_PROMPTS[role], robot=self.robot)
        text = f"{role_prompt}\n\n## Environment\n" + "\n".join(lines)
        if manual := self.manual(role):
            text += f"\n\n{manual}"
        if role in (WRITER, REVIEWER):
            return text
        path = skills / (f"{CARDS}/{lookup.COMMON}.md" if role == S1 else S2_SKILL)
        body = re.sub(r"\A---\n.*?\n---\n", "", path.read_text(), count=1, flags=re.S).strip() if path.is_file() else ""
        if body:                                            # the card common: its body, not its front matter
            text += f"\n\n## Current {path.relative_to(self.root)}\n{body}"
        if role == S1 and (cards := lookup.cards(self.root)):        # not common: it is above in full
            text += (f"\n\n## Skill cards ({skills / CARDS}/<name>.md: Read a card when its situation applies; in the "
                     "robot phases the lookup tool searches them; a picture `images/...` is in "
                     f"{skills}/images/)\n" + "\n".join(f"- {c['name']}: {c['when']}" for c in cards))
        return text

    def side_lines(self, role):
        """The writer's / reviewer's injected lines: no robot, the run's records, the writer's copy, the cards' format,
        how code runs in the sandbox, the writer's pip, the tool manual."""
        work, python = self.cwds.get(WRITER, self.root), self.config["tools_python"]
        lines = [f"- Robot for this run: {self.robot}. No robot tools are available.",
                 f"- The run's records (read-only): {self.root}/logs/<round>/."]
        if self.backend(role) != "agy":
            lines.append("- The shell " + ("can access public websites through its proxy." if role == WRITER else
                                            "has no network access."))
        if role == WRITER:
            lines += [f"- Your copy of the library: {work}: tools/ (not tools/_common.py), skills/{CARDS}/<name>.md "
                      f"(S1's skill cards), skills/{S2_SKILL} (A's and B's) and skills/images/s1_*, s2_* (their "
                      "pictures). Only these are merged into the live library; anything else you write is dropped. "
                      "The copy is refreshed from the live library at the start of every cycle.",
                      "- Skill cards: one skill per card, a line `---`, `name: <name>` (the file name: lowercase "
                      "letters, digits, -), `when: <one sentence: the situation it applies to>`, a line `---`, then "
                      "the body (free markdown); a Write / Edit that breaks this is refused. To delete a card, Write "
                      "it as an empty file."]
        else:
            lines.append(f"- The writer's copy (read-only for you): {work}; the live library: {self.root}/tools and "
                         f"{self.root}/{library.SKILLS}.")
        lines += [f"- The sandbox starts in {self.cwd(role)}. In the library, "
                  + ("only tools/, skills/ and packages/ are" if role == WRITER else "nothing is")
                  + f" writable. Use /tmp for temporary files. PYTHONPATH starts with the copy and then {REPO}. "
                  f"`$COHERE_PYTHON` = {python} (numpy, opencv, scipy, trimesh).",
                  "- Only use dependencies preinstalled in this interpreter for published tools. "
                  "Temporary pip installs are available to the writer alone and are never published.",
                  f"- Tool manual: {work}/tools/tools.md (Part 1a: using the tools; Part 1b: writing tools and the "
                  "registration requirements; Part 2: evolved tools)."]
        return lines

    def manual(self, role):
        """How ``role`` calls tools on its backend (coevolve/manuals/<backend>.md), or "": S1's on either backend (MCP
        names and ToolSearch / the cohere function), another role's on a backend other than Claude only (on Claude it
        calls its few tools natively).  A line tagged ``- [S1] `` / ``- [A, B] `` (indented or not) is kept, untagged,
        for those roles only (the writer and the reviewer: untagged lines only); a markdown checkbox ``- [ ] `` /
        ``- [x] `` is an ordinary line; any other tag is an error."""
        backend, lines = self.backend(role), []
        if role != S1 and backend == "claude":
            return ""
        for line in (MANUALS / f"{backend}.md").read_text().strip().splitlines():
            tag = ROLE_TAG.match(line)
            tag = None if tag and tag[2] in CHECKBOX else tag
            if tag and tag[2] not in ("S1", "A, B"):
                raise ValueError(f"coevolve/manuals/{backend}.md: unknown role tag {tag[0].strip()!r} (S1 or A, B)")
            if tag is None or tag[2] == {S1: "S1", "A.s2": "A, B", "B.s2": "A, B"}.get(role):
                lines.append(line if tag is None else f"{tag[1]}- {line[tag.end():]}")
        return "\n".join(lines)

    async def recommend(self, goal=None, failure=None, trigger=None, live=None):
        """The recommender's line for S1 and its log record (recommend.py), or ("", None): none configured, no goal,
        or a halt (an account hold among them: no model call)."""
        if self.recommender is None or goal is None or self.halt:
            return "", None
        return await self.recommender(goal, failure, trigger, live)

    def tool_failed(self, tool, text):
        """An S1 robot tool's result with an error_code (Logger.on_fail; not a stop), a goal open: the recommender
        asked beside it -- the result never waits, every such failure asked on (asynchronously) --; its line goes
        to S1 as a message of its own (``tool_hint``)."""
        if (failure := recommend.failure(tool, text)) and self.recommender and self.bus and self.bus.busy:
            task = asyncio.create_task(self.tool_hint(self.bus, self.logger, self.bus.goal, failure))
            self.hints.add(task)
            task.add_done_callback(self.hints.discard)

    async def tool_hint(self, bus, logger, goal, failure):
        """``failure``'s recommendation, logged; a line, if that goal is still open, to S1 (advisory: ``done`` does not
        wait for it), else dropped (so marked: not in the hit rate); no call when that goal closed while it waited."""
        def live():
            return bool(bus.busy and bus.goal and goal and bus.goal[0] is goal[0])
        line, record = await self.recommend("\nUpdate: ".join(filter(None, goal or ())), failure, "tool", live)
        sent = bool(line and live() and await bus.report(line, advisory=True))
        if record:
            logger.message(S1, {"recommend": record | ({"dropped": True} if line and not sent else {})})
        if sent:
            logger.message(S1, {"inbound": line, "from": "recommender"})

    def check_hold(self, msg):
        if hold := account_hold(msg):
            self.on_hold(hold)

    def prompt(self, name, **values):
        """Format the phase template with any configured deadline."""
        if name in ("build", SOLVE) and "minutes" not in values:
            timeout = self.config["phases"][name]["timeout_s"]
            values["minutes"] = None if timeout is None else f"{timeout / 60:g}"
        return prompt(PROMPTS, name, **values)

    def phase_servers(self, name, role, on_accept):
        """``role``'s in-process servers in phase ``name``: ``ctl`` (phase_done -> ``on_accept``; the review phase's
        with the verdict) and, in the robot phases, ``bus``."""
        if name in QUIET:
            return {"ctl": ctl.server(on_accept, review=name == REVIEW)}

        def check_selection(args):
            if args["status"] == "ok" and not self.bus.to_b:
                return "Select an available task with send_to_b before completing build."

        return {"ctl": ctl.server(on_accept, judge=name == "judge", goal_open=lambda: self.bus.busy,
                                  guard=check_selection if name == "build" else None),
                "bus": self.bus.server(role, to_b=name == "build")}

    def s1_servers(self):
        """S1's in-process server in the robot phases: ``goal`` (done, bus.py)."""
        return {"goal": self.bus.goal_server()}

    def clear(self, role, sid, write=True):
        """Clear the role's Claude session transcript when it is worth it (context.py), logged.  ``write`` False: only
        whether it would be.  -> the clear's stats or None."""
        cfg = context.settings(self.config)
        if not cfg or not sid:
            return None
        try:
            stats = context.clear_transcript(transcript(self.cwd(role), sid), cfg, write)
        except Exception as error:                            # noqa: BLE001 -- the session simply stays long
            print(f"  [clear] {role} {sid[:8]}: not cleared ({type(error).__name__}: {error})")
            return None
        if stats and write:
            print(f"  [clear] {role} {sid[:8]}: {context.summary(stats)}")
            if self.logger:
                self.logger.message(role, {"context_cleared": stats})
        return stats

    async def maybe_clear_s1(self):
        """Between goals (S1 out of its turn, no goal open, its queue through): clear S1's context when its last model
        call read >= ``context_clear.trigger_tokens`` and the clear saves >= ``min_saving_tokens`` (context.py).
        Codex: a new thread (CodexClient.clear_context).  Claude: S1's CLI is closed, its transcript rewritten
        (options) and S1 reconnected on it; that reconnect failing, the transcript is restored and S1 reconnected once
        more; that failing too, S1 is lost (the phase ends on ``s1_lost``)."""
        cfg, live = context.settings(self.config), self.s1_live
        if not cfg or not live or self.bus.active or self.queue_busy() or self.halt:
            return None
        if self.backend(S1) == "codex":
            try:
                sid, stats = await live[0].clear_context(cfg)
            except Exception as error:                        # noqa: BLE001 -- S1 goes on uncleared
                print(f"  [clear] S1 codex clear skipped: {error}")
                return None
            if stats:
                self.bus.session_id = sid
                self.keep(S1, sid, self.bus.cost)
            return stats
        sid = self.bus.session_id
        if not self.clear(S1, sid, write=False):              # not worth a reconnect (and a cache miss)
            return None

        async def reconnect(clear):                           # S1's CLI again on its session
            client = self.client(S1, self.options(S1, self.gate.phase, self.s1_servers(), *self.s1_limits, sid,
                                                  clear=clear))
            try:
                await client.connect()
            except BaseException:
                await self.close(client, None)
                raise
            self.bus.attach(client)
            self.s1_live = [client, asyncio.create_task(self.pump(client, S1))]

        await self.close(live[0], live[1])
        path = transcript(self.root, sid)
        original = path.read_bytes()
        try:
            await reconnect(clear=True)
            return True
        except Exception as error:                            # noqa: BLE001
            print(f"  [clear] S1 reconnect after clearing failed ({error}): transcript restored, reconnecting")
            path.write_bytes(original)
            try:
                await reconnect(clear=False)
            except Exception as again:                        # noqa: BLE001 -- S1 is gone: the phase ends on it
                self.bus.s1, self.s1_live = None, None
                self.s1_lost = f"S1 lost: its reconnect after context clearing failed ({type(again).__name__}: {again})"
                print(f"  [clear] {self.s1_lost}")
        return None

    def options(self, role, phase, servers, budget, max_turns, resume=None, compacting=False, clear=True):
        if resume and not compacting and clear and self.backend(role) == "claude":
            self.clear(role, resume)
        hooks = {"PreToolUse": [HookMatcher(hooks=[self.gate.hook(role)])],
                 "PostToolUse": [HookMatcher(hooks=[self.logger.hook(role)])],
                 "PostToolUseFailure": [HookMatcher(hooks=[self.logger.hook(role)])]}
        cli_env = {}
        if phase in QUIET:
            tools = ["Read", "Edit", "Write", "Glob", "Grep", "Bash", "WebSearch", "WebFetch"] if role == WRITER else \
                ["Read", "Glob", "Grep", "Bash"] if role == REVIEWER else \
                ["Read", "Glob", "Skill"]                               # A, B, S1: only /compact
            allowed = [f"mcp__{s}" for s in servers]
        else:
            shared = fixed_tools(self.robot)
            env = {**self.tools_env, **({"COHERE_QUEUE_DIR": str(self.queue_dir)} if role == S1 else
                                        {"COHERE_TOOLS_ONLY": ",".join(shared)})}   # S2 sees only what it may call
            servers = {**servers, "tools": {"type": "stdio", "command": self.config["tools_python"],
                                            "args": [str(REPO / "tool_server/mcp_server.py")], "env": env}}
            if role == S1:                    # its MCP tools load on demand: ToolSearch (config tool_search)
                search = str(self.config.get("tool_search", "true"))
                tools = ["Read", "Edit", "Write", "Skill", "Bash", "WebSearch", "WebFetch"] + (
                    ["ToolSearch"] if search != "false" else [])
                allowed = ["mcp__tools", "mcp__goal"]
                cli_env = {"ENABLE_TOOL_SEARCH": search, _common.QUEUE_KEY_ENV: QUEUE_KEY}
            else:                             # A, B: they write nothing; B (it only solves): no Grep (the gate)
                tools = ["Read", "Glob", *(() if role == "B.s2" else ("Grep",)), "Skill"]
                allowed = ["mcp__ctl", "mcp__bus"] + [f"mcp__tools__{n}" for n in shared]
        # S1 on system1, A and B on system2, the writer and the reviewer on "writer", "reviewer" (models / effort).
        system = role if role in (WRITER, REVIEWER) else "system1" if role == S1 else "system2"
        # A file avoids command-line length limits. Refresh the prompt even on resumed sessions.
        prompt = self.logger.dir / f"system-{role}-{phase}.md"
        prompt.write_text(self.system_prompt(role))
        models, efforts = self.config["models"], self.config.get("effort", {})
        return ClaudeAgentOptions(
            model=models.get(system), effort=efforts.get(system),
            cwd=str(self.cwd(role)), setting_sources=["project"], strict_mcp_config=True,
            mcp_servers=servers, tools=tools, allowed_tools=tools + allowed, permission_mode="dontAsk", env=cli_env,
            system_prompt={"type": "file", "path": str(prompt)}, hooks=hooks, max_turns=max_turns,
            max_budget_usd=budget, resume=resume, extra_args={"system-prompt-snapshot": "off"},
            max_buffer_size=64 << 20)   # a tool result with several camera images can pass the 1 MB default

    async def pump(self, client, source):
        """Forward a client's messages to the episode's event queue as (source, message); None / exception at end."""
        try:
            async for msg in client.receive_messages():
                await self.events.put((source, msg))
            await self.events.put((source, None))
        except Exception as failure:                     # noqa: BLE001 -- reported by the reader
            await self.events.put((source, failure))

    @staticmethod
    async def close(client, reader):
        if reader:
            reader.cancel()
        try:
            await client.disconnect()
        except Exception:                                     # noqa: BLE001
            pass

    async def tell(self, client, role, text):
        """A message from the orchestrator into ``role``'s session (logged as inbound)."""
        await client.query(text)
        self.logger.message(role, {"inbound": text, "from": "orchestrator"})

    async def s1_event(self, msg):
        """An S1 message (or a queued action's end report): log it, track S1's turn and goal (bus.feed); at a turn end
        with no goal open, maybe clear S1's context."""
        if msg is None or isinstance(msg, Exception):
            print(f"  [S1] session ended: {msg!r}")
            if self.bus.busy:
                await self.bus.deliver("error", f"S1's session ended: {msg!r}")
            self.bus.s1, self.bus.in_turn = None, False
            return
        if isinstance(msg, dict):                             # watch_queue: a queued action ended
            await self.push_report(msg)
            return
        self.log_message(S1, msg)
        if isinstance(msg, ResultMessage):
            self.s1_tokens += self.tokens(msg)
        if hold := account_hold(msg):
            self.on_hold(hold)                                # the phase ends on the halt
            self.bus.close("account hold")                    # no [S1 error]: the s2's turn would hit the hold too
        await self.bus.feed(msg)                              # out of quota: the goal closes with [S1 error]
        if isinstance(msg, ResultMessage) and not self.bus.active and not self.s1_lost:
            await self.maybe_clear_s1()

    def _rel_report_image(self, raw_path):
        if not raw_path:
            return None
        p = Path(raw_path)
        ep_dir = getattr(getattr(self, "logger", None), "dir", None)
        if ep_dir and p.is_relative_to(ep_dir):
            return str(p.relative_to(ep_dir))
        q_dir = getattr(self, "queue_dir", None)
        if q_dir and p.is_relative_to(q_dir):
            return f"queue/{p.relative_to(q_dir)}"
        return None

    # -- S1's action queue (tool_server's, through <episode>/queue/) ---------------------------------------------
    async def push_report(self, report):
        """A queued action's end report (text + camera strip + optional hook images) into S1's session (bus.report),
        in the order it came with the goals (bus.in_order); a FAILED one (not CANCELLED: S1's own stop), a goal open,
        with the recommender's line (S1's done waits meanwhile: the report is on its way)."""
        try:
            await self._push_report(report)
        finally:
            self.reports_on_the_way -= 1

    async def _push_report(self, report):
        if report.get("error_code") in STOP_CODES:           # taken over / session gone, as for a tool result
            self.on_stop(report["error_code"])
        image, report_images = None, []
        if report.get("image"):
            try:
                image = base64.b64encode(Path(report["image"]).read_bytes()).decode()
                if rel := self._rel_report_image(report["image"]):
                    report_images.append({"path": rel, "label": "cameras"})
            except OSError:
                pass
        extra_images = []
        for entry in report.get("hook_images") or ():
            if isinstance(entry, dict) and entry.get("image"):
                try:
                    b64 = base64.b64encode(Path(entry["image"]).read_bytes()).decode()
                    label = entry.get("label") or "after_motion"
                    extra_images.append((label, b64))
                    if rel := self._rel_report_image(entry["image"]):
                        report_images.append({"path": rel, "label": label})
                except OSError:
                    pass
        goal = None                           # the goal it worked on (as opened, its latest update), the failure
        if not report.get("ok", True) and self.bus.busy and self.bus.goal and report.get("error_code") != "CANCELLED":
            goal = "\nUpdate: ".join(filter(None, self.bus.goal))     # (CANCELLED: S1's own stop; a stop code: halted)
        error = str(report.get("error") or "").split("\n")[0]        # the error sentence only (no arms, cameras)
        async with self.bus.in_order(self.recommend(goal, f"{report.get('name')} {report.get('error_code')}: {error}"
                                                    )) as (hint, record):
            pushed = await self.bus.report(report["text"], image, extra_images, hint)
            extra = {"report_images": report_images} if report_images else {}
            text = "\n".join(filter(None, (report["text"], hint if pushed else "")))    # what S1 sees (held: no line)
            self.logger.message(S1, {"inbound": text, "from": "queue", **extra} if pushed else {"held": text, **extra})
            if record:
                self.logger.message(S1, {"recommend": record | ({"dropped": True} if hint and not pushed else {})})

    def queue_running(self):
        """Only live queued work needs cancellation. A dead tool server can leave a stale busy flag."""
        try:
            state = json.loads((self.queue_dir / "state.json").read_text())
            return bool(state.get("busy")) and ("pid" not in state or pid_alive(state["pid"]))
        except (OSError, ValueError, AttributeError, TypeError):
            return False

    def queue_busy(self):
        """S1's done also waits for reports that are on their way."""
        return self.queue_running() or self.reports_on_the_way > 0 or any(self.queue_dir.glob("report-*.json"))

    async def watch_queue(self):
        """The tool_server's end reports (<episode>/queue/report-*.json, oldest first) -> the event queue as S1
        events; read ones move to queue/done/."""
        done = self.queue_dir / "done"
        done.mkdir(parents=True, exist_ok=True)
        while True:
            for path in sorted(self.queue_dir.glob("report-*.json")):
                try:
                    report = json.loads(path.read_text())
                    path.replace(done / path.name)
                except (OSError, ValueError):
                    continue
                self.reports_on_the_way += 1
                await self.events.put((S1, report))
            await asyncio.sleep(0.25)

    async def settle_s1(self, reason, wait_s=30.0, *, lost=False):
        """Close S1's goal (interrupt it, cancel the robot's motion: bus.stop), then wait for the end of its turn."""
        if not self.bus.active and not (lost and self.queue_running()):
            return
        await self.bus.stop(reason)
        deadline = time.monotonic() + wait_s
        while self.bus.in_turn and time.monotonic() < deadline:
            try:
                source, msg = await asyncio.wait_for(self.events.get(), deadline - time.monotonic())
            except asyncio.TimeoutError:
                break
            if source == S1:
                await self.s1_event(msg)

    # -- one phase -------------------------------------------------------------------------------------------
    async def phase(self, name, role, text, resume=None):
        """``role``'s session for one phase: send ``text``, route S1's events, nudge, until phase_done with S1 idle, a
        timeout, a halt or a failure (a turn on the usage limit: OUT_OF_QUOTA).  -> the phase record."""
        tracker, started, robot = PhaseTracker(self.config["max_nudges"]), time.monotonic(), name not in QUIET
        work = name in ("build", SOLVE)
        self.gate.phase = self.logger.phase = name
        self.s1_lost = None
        limits, error, reader = self.config["phases"][name], None, None
        timeout = limits["timeout_s"]
        deadline = float("inf") if work and timeout is None else started + timeout
        base, s1_base = self.session_cost.get(resume, 0.0), self.bus.cost    # resumed sessions' cost so far
        tokens, s1_tokens = 0, self.s1_tokens
        sent = self.bus.sent.get(role, 0)
        print(f"\n== {name} ({role}) ==")
        servers = self.phase_servers(name, role, lambda args: setattr(tracker, "ctl", args))
        budget = session_budget(base, limits["budget_usd"])

        client = self.client(role, self.options(role, name, servers, budget, limits["max_turns"], resume))
        try:
            await client.connect()
            if robot:                                        # S1's outcome goes to this client, a turn to run
                self.bus.s2, self.bus.on_deliver = {role: client}, tracker.delivered
            self.bus.clock = (started, timeout / 60) if name == SOLVE and timeout is not None else None
            if not robot:
                self.logger.sender = None                    # no S1 at work: its lines are for no sender
            await self.tell(client, role, text)
            reader = asyncio.create_task(self.pump(client, client))
            while True:
                await self.bus.overdue()                         # S1 waited in vain: nudge it
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    error = f"timeout after {timeout:.0f} s"
                    break
                try:
                    source, msg = await asyncio.wait_for(self.events.get(), min(remaining, GRACE_S))
                except asyncio.TimeoutError:
                    action = tracker.check(self.bus.active)
                else:
                    if source == S1:
                        if work and (msg is None or isinstance(msg, Exception)):
                            self.s1_lost = f"S1 lost: {msg!r}"
                        elif work and out_of_quota(msg, self.backend(S1)):
                            self.s1_lost = f"{OUT_OF_QUOTA} (S1, {self.backend(S1)})"
                        elif work and isinstance(msg, ResultMessage) and msg.subtype == "error_max_budget_usd":
                            self.s1_lost = "S1: error_max_budget_usd"
                        if self.s1_lost:
                            self.bus.close(self.s1_lost)  # even a success-shaped quota stop cannot start another turn
                        await self.s1_event(msg)
                        action = tracker.check(self.bus.active or self.s1_lost or self.halt)
                    elif source is not client:
                        continue                                 # left over from an earlier phase's client
                    elif msg is None or isinstance(msg, Exception):
                        error = f"SDK session ended: {msg!r}"
                        break
                    else:
                        self.log_message(role, msg)
                        if isinstance(msg, ResultMessage):
                            tokens += self.tokens(msg)
                        action = tracker.feed(msg, self.bus.active or self.halt)
                        if hold := account_hold(msg):
                            self.on_hold(hold)                   # the phase ends on the halt
                        elif out_of_quota(msg, self.backend(role)):   # nothing to nudge: the phase ends on it
                            error = f"{OUT_OF_QUOTA} ({self.backend(role)}): {str(msg.result)[:300]}"
                            break
                if self.halt:
                    error = f"halted: {self.halt}"
                    break
                if robot and self.s1_lost:
                    error = self.s1_lost
                    break
                if work and tracker.error:
                    error = tracker.error
                    break
                if action == "nudge":
                    print(f"  [orchestrator] nudge {tracker.nudges}: {name}")
                    await self.tell(client, role, self.prompt("nudge", tool="phase_done"))
                elif action == "fail":
                    error = tracker.error or f"turn ended without phase_done after {tracker.nudges} reminders"
                    break
                elif action == "done":
                    break
        except Exception as failure:                          # noqa: BLE001
            error = f"{type(failure).__name__}: {failure}"
        finally:
            self.bus.s2, self.bus.clock, self.bus.on_deliver = {}, None, None
            await self.settle_s1(f"{name} ended: {error}", lost=bool(self.s1_lost))
            await self.close(client, reader)
        result = None if work and error else tracker.ctl
        cost = cost_delta(tracker.cost, base) if tracker.session_id else None
        s1_cost = cost_delta(self.bus.cost, s1_base) if robot else 0.0
        total = sum_cost(cost, s1_cost)
        s1_tokens = self.s1_tokens - s1_tokens if robot else 0
        self.keep(role, tracker.session_id, session_cost(base, tracker.cost))
        status = result.get("status", "ok") if result else "halted" if self.halt else \
            "timeout" if error and error.startswith("timeout") else "failed"
        record = dict(phase=name, role=role, status=status, error=error, result=result,
                      summary=(result or {}).get("summary"), verdict=(result or {}).get("verdict"),
                      cost=recorded_cost(total), s2_cost=recorded_cost(cost), s1_cost=recorded_cost(s1_cost),
                      tokens=tokens + s1_tokens, s1_tokens=s1_tokens,
                      duration_s=round(time.monotonic() - started, 1), session_id=tracker.session_id or resume,
                      s1_session_id=self.bus.session_id if robot else None, nudges=tracker.nudges,
                      s1_messages=self.bus.sent.get(role, 0) - sent)
        self.add_cost(total)
        print(f"== {name} ({role}): {status}{' verdict=' + record['verdict'] if record['verdict'] else ''} "
              f"{display_cost(total)} ({role} {display_cost(cost)}, S1 {display_cost(s1_cost)}) "
              f"{tokens + s1_tokens:,} tokens (S1 {s1_tokens:,}) "
              f"{record['duration_s']} s{' error=' + error if error else ''}"
              f"\n   {str(record['summary'] or result or '')[:300]}")
        return record

    async def run_phase(self, name, role, text, resume=None):
        """phase(), its record added to the episode's phases.json."""
        record = await self.phase(name, role, text, resume=resume)
        self.phases.append(record)
        (self.logger.dir / "phases.json").write_text(json.dumps(self.phases, ensure_ascii=False, indent=1))
        return record

    def log_message(self, role, msg):
        self.logger.message(role, {"msg": compact(msg)})
        if isinstance(msg, AssistantMessage):
            for block in msg.content:
                if isinstance(block, TextBlock) and block.text.strip():
                    print(f"  {role}: {block.text.strip()[:240]}")
                elif isinstance(block, ToolUseBlock):
                    print(f"  {role} -> {block.name} {json.dumps(block.input, ensure_ascii=False)[:160]}")

    def lane(self, d, work, review):
        """This run as a writer / reviewer cycle sees it, beside the episodes (writer.py): the same config, sessions,
        accounts and prompts; its own logger on episode dir ``d`` (the last round it covers: its phases go on in that
        round's logs and phases.json), gate (no robot; its root ``work``: the writer's copy), event queue and an idle
        bus; the sessions' working directories: the writer's ``work``, the reviewer's ``review`` (its project settings
        and instruction files are none the writer wrote).  Its cost goes back to this run's ``spent`` (writer.py)."""
        lane = copy.copy(self)
        lane.cwds, lane.s1_live, lane.events = {WRITER: Path(work), REVIEWER: Path(review)}, None, asyncio.Queue()
        lane.spent = 0.0
        lane.logger = Logger(d)
        lane.gate = Gate(work, robot=self.robot)
        lane.gate.python, lane.gate.on_deny = self.config["tools_python"], lane.logger.denied
        lane.gate.records, lane.gate.cwds = self.root, lane.cwds
        lane.bus = Bus(lambda: None, lane.logger)
        lane.phases = json.loads((d / "phases.json").read_text()) if (d / "phases.json").exists() else []
        return lane

    # -- one episode -----------------------------------------------------------------------------------------
    async def episode(self):
        """Run one episode with the supplied task list and a single library snapshot."""
        ep = f"{time.strftime('%Y%m%d-%H%M%S')}-{self.robot}"
        d = self.root / "logs" / ep
        d.mkdir(parents=True)
        self.logger = Logger(d, on_stop=self.on_stop, on_fail=self.tool_failed)
        self.gate.on_deny, self.gate.on_flag = self.logger.denied, self.logger.flagged
        self.queue_dir, self.reports_on_the_way = d / "queue", 0
        self.bus = Bus(self.cancel_motion, self.logger, self.queue_busy, self.recommend,
                       lambda: self.prompt("goal_nudge"), self.config["max_nudges"])
        self.bus.choices = self.choices
        self.events = asyncio.Queue()
        self.out = {"build": None, "solve": None, "judge": None, "verdict": None, "task": None, "judge_summary": None,
                    "tools": None}
        self.phases = []
        self.log_compacted(await self.maybe_compact())
        if self.fleet:
            self.out["sync"] = await fleet.sync(self.root, self.config["tools_python"])
            print(f"  [fleet] sync with main: {self.out['sync']}")
        if self.writer and not self.held():
            await self.writer.boundary(ep)
        library.require_clean(self.root)
        rev = library.git_rev(self.root)
        start = library.contents(self.root, common=True)    # after the fleet sync and the writer's merge
        self.bus.news, self.bus.on_news = library.s1_news(self.root, start)   # with S1's first goal: what changed
        if self.recommender and not self.held():           # its catalog: the episode's library
            if done := await self.recommender.prepare(self.root, self.config["tools_python"], d):
                self.log_compacted([self.compacted(recommend.ROLE, self.recommender.sid, *done)])

        if not self.held():
            await self.robot_phases(ep, d)
        work = profile.episode(d, self.robot)
        code = await self.close_episode(ep, d, start, rev)
        rec_cost = self.recommender.take() if self.recommender else 0.0   # its calls' cost (a /compact: a phase's)
        self.add_cost(rec_cost)
        library.append_history(self.root, {
            "episode": ep, **self.out,
            "cost": recorded_cost(sum_cost(rec_cost, *(p["cost"] for p in self.phases))),
            "tokens": sum(p.get("tokens") or 0 for p in self.phases), "library_rev": rev, "code_rev": code,
            "halt": self.halt,
            "s1": summarize(work["instructions"]), "s1_turns": work["turns"],
            "s1_tool_calls": sum(work["tools"].values()), "s1_tools": work["tools"], "s1_queued": work["queued"],
            **({"recommend": rec} if (rec := recommend.summary(d)) else {})})
        if self.halt:
            return self.halt if self.held() else f"robot {self.halt}"

    async def robot_phases(self, ep, d):
        """Use one S1 session for build, solve and judge."""
        limits = self.config["system1"]
        resume = self.resume_id(S1)
        if resume:                                         # the bus counts S1's cost on from the session's total
            self.bus.session_id, self.bus.cost = resume, self.session_cost.get(resume, 0.0)
        budget = session_budget(self.bus.cost, limits["budget_usd"])
        self.s1_limits = (budget, limits["max_turns"])
        s1 = self.client(S1, self.options(S1, "build", self.s1_servers(), budget, limits["max_turns"], resume))
        reader = None
        watcher = asyncio.create_task(self.watch_queue())
        try:
            await s1.connect()
            self.bus.attach(s1)
            reader = asyncio.create_task(self.pump(s1, S1))
            self.s1_live = [s1, reader]
            await self.build_solve_judge(ep, d)
        finally:
            await self.settle_s1("episode stopping", wait_s=10.0)
            self.bus.s1 = None
            if self.s1_live:                              # maybe_clear_s1 may have swapped in a new client
                s1, reader = self.s1_live
            self.s1_live = None
            await self.close(s1, reader)
            watcher.cancel()
        self.keep(S1, self.bus.session_id, self.bus.cost)

    async def build_solve_judge(self, ep, d):
        """Coevolve's robot phases: A builds the scene and sends B its task, B solves it, A judges."""
        tasks = "\n".join(f"{number}. {text}" for number, text in self.bus.choices.items())
        build = self.prompt("build", episode=ep) + "\n\nTask list:\n" + tasks
        rec = await self.run_phase("build", "A.s2", build, resume=self.resume_id("A.s2"))
        self.out["build"], task = rec["status"], self.bus.to_b
        if task:
            (d / "task.md").write_text(task)
            self.out["task"], self.out["item"] = task, self.bus.item
        if not task or rec["status"] != "ok" or self.halt:
            return
        a = rec["session_id"]
        rec = await self.solve(ep, task)
        self.out["solve"] = rec["status"]
        if not self.halt:
            claim = rec["summary"] or f"(B did not call phase_done: {rec['error']})"
            judge = self.prompt("judge", episode=ep, claim=claim)
            judge += f"\n\nJudge this episode's task {self.bus.item} against the full requirements given to B:\n{task}"
            rec = await self.run_phase("judge", "A.s2", judge, resume=a)
            self.out["judge"], self.out["verdict"], self.out["judge_summary"] = \
                rec["status"], rec["verdict"], rec["summary"]

    async def solve(self, ep, task):
        """B's solve phase on ``task``.  -> its record."""
        return await self.run_phase("solve", "B.s2", self.prompt("solve", episode=ep, task=task),
                                    resume=self.resume_id("B.s2"))

    async def close_episode(self, ep, d, start, rev=None):
        """Restore the snapshot and protected commits. Only a clean library can be shared."""
        if rev and library.git_rev(self.root) != rev:
            # A protected edit reached this checkout mid-episode. Trust only its committed files,
            # never subsequent changes by a tool (including changes to the very same files).
            edits = {r["rev"]: r["paths"] for r in decisions.load(self.root)}
            for commit in library.git(self.root, "rev-list", "--reverse", f"{rev}..HEAD", check=True).stdout.splitlines():
                for path in edits.get(commit, ()):
                    if (entry := decisions.entry(self.root, commit, path)) is None:
                        start.pop(path, None)
                    else:
                        start[path] = entry
        changed = library.changes(library.contents(self.root, common=True), start)
        library.put(self.root, changed)
        self.out["tools"] = "reverted" if changed else "unchanged"
        if changed:
            self.out["reverted"] = sorted(changed)
            self.logger.message("orchestrator", {"reverted": sorted(changed)})
            print(f"  [tools] the library changed during the episode: REVERTED {', '.join(sorted(changed))}")
        # Files outside the managed snapshot belong to the operator. Never stage or erase them.
        library.require_clean(self.root)
        code = library.code_rev()
        if self.fleet:                                     # share this episode's skills / tools with the fleet
            self.out["merge"] = await fleet.merge(self.root, self.config["tools_python"])
            print(f"  [fleet] merge with main: {self.out['merge']}")
        return code

    async def run(self):
        os.environ.pop("COHERE_CODEX_PROXY", None)  # Only app-server should receive it.
        prepare_env(self.config.get("proxy"))
        print(f"robot {self.robot}: session {self.attach().get('state')}; root {self.root}")
        threading.Thread(target=self._ping, daemon=True).start()
        try:
            for n in (range(1, self.episodes + 1) if self.episodes else itertools.count(1)):   # 0 = no limit
                if self.budget_reached():
                    print(f"Stopping at run_budget_usd={self.config['run_budget_usd']} ({display_cost(self.spent)})")
                    break
                if not self.yes:
                    await asyncio.to_thread(input, f"\nEpisode {n}/{self.episodes or '∞'}: Enter to start, Ctrl-C to stop ")
                stop = await self.episode()
                if stop:
                    print(f"\nSTOP: {stop}")
                    break
            if self.writer and not self.halt:
                await self.writer.finish()
        finally:
            self._ping_stop.set()
            if self.writer:                               # cut short (Ctrl-C, a hold): a finished cycle still lands
                await self.writer.landed("the run's end")
            if self.recommender:
                for task in (hints := [*self.hints]):     # failed tool calls' recommendations still waiting
                    task.cancel()
                await asyncio.gather(*hints, return_exceptions=True)
                await self.recommender.close()
        print(f"\ndone: {display_cost(self.spent)}. The robot session stays open; finish it with python3 -m robot finish")
