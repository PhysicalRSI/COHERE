"""Deterministic hooks (run in the orchestrator, not by a model): PreToolUse gate and PostToolUse logger.

Every SDK session gets its own hook callables bound to its role: "A.s2", "B.s2", "S1", "writer" or "reviewer".
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
import re
import shlex
import shutil

import subprocess
import sys
import time
import urllib.parse

from claude_agent_sdk import ResultMessage, SystemMessage
from robot import audio

from . import library
from .egress import FORWARD, PORT, PYTHON, proxy_env, public
from .library import REPO, runtime, transcripts

S1 = "S1"
WRITER, REVIEWER = "writer", "reviewer"   # build tools / S1's skills from its records, gate them; no robot
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
READ_TOOLS = {"Read", "Glob", "Grep"}
FREE_TOOLS = {"Skill", "ToolSearch"}
WEB_TOOLS = {"WebSearch", "WebFetch"}          # S1's (its prompt: "any method is open") and the writer's
WEB_ONLY = ("WebFetch reaches only the public web: an http(s) URL with a host name (no IP address) on port 443 or 80, "
            "whose addresses are all public -- nothing on this machine or the local network")
FIXED_TOOLS = ("observe", "status", "emergency_stop")  # tools MCP server tools every robot-phase role may call
STOP_CODES = ("TAKEN_OVER", "SESSION_ENDED", "NO_SESSION")
EMERGENCY_STOP = "EMERGENCY_STOP"                   # Logger.on_stop code: an agent's emergency_stop went through
TOOLS_MCP = "mcp__tools__"
COMPACT = "compact"                      # a session's /compact between episodes (Orchestrator.compact)
WRITE, REVIEW = "write", "review"        # the writer's and the reviewer's cycle, beside the episodes (writer.py)
QUIET = (COMPACT, WRITE, REVIEW)         # phases without the robot
SOLVE = "solve"
# <root>/skills/ (library.SKILLS) holds the skills, which only the writer writes (in its copy):
CARDS = "s1_skills"                     # skills/s1_skills/<name>.md: S1's skill cards (format: tool_server/lookup.py)
S2_SKILL = "s2_skill.md"                # skills/s2_skill.md: A's and B's one skill file
PICTURES = {S1: "s1_", "A.s2": "s2_", "B.s2": "s2_"}   # skills/images/<prefix>*: the pictures of a role's skills
S1_SKILLS = "S1 may read only its own skills (skills/s1_skills/, skills/images/s1_*)"   # S1 knows no other agent
SOLVE_READ = "Read only skills/s2_skill.md and its pictures skills/images/s2_*."   # B (it only solves): its refusal
SCRATCH_ONLY = "files are read-only for you (skills/, tools/): put temporary files in tools/.scratch/"
READ_ONLY = "files are read-only for you"   # A, B, the reviewer: they write nothing
HIDDEN = ("off limits here, as in your Bash sandbox: /proc, credentials, device tokens, the repo's top-level docs and "
          "the rest of /home but the repo and this run")
AGY_OWN = f"{library.AGY_ROOT} is off limits (private homes: logins and sessions)"   # agy's (agy.py)
GLOB_UP = "a Glob pattern may not climb out with '..': give the directory as its path"
QUEUES = 6                           # S1's queue reports: of this many episodes (compact_every 2, and a margin)
BASH_DENY = [(re.compile(p), why) for p, why in (        # S1's Bash: a hit is refused
    (r"\brobot\s+(finish|reset|session)\b|-m\s+robot\b", "the robot CLI (finish/reset/session) is for the human"),
    (r"coevolve", "the coevolve orchestrator is off limits"))]
BASH_FLAGS = [(re.compile(p), why) for p, why in (       # S1's Bash: a hit is logged, not blocked
    (r"\.runtime", ".runtime/ is off limits"),            # .runtime/coevolve/, logs/, skills/: its sandbox hides them
    (r"(^|[\s/'\"=])logs(/|$|[\s'\";|&)])", "logs/ is off limits"),
    (r"s2_skill|skills/images/(s2|[ab])_|(^|[\s/'\"=])skills/(images/)?\*", S1_SKILLS),
    (r"\bsudo\b", "no sudo"), (r"\bssh\b", "no ssh"),
    (r"\b(kill|pkill|killall)\b", "do not kill processes"), (r"\bsystemctl\b", "no systemctl"),
    (r"\bgit\b", "git is for the human"), (r"\brm\b[^;&|]*\s(-[a-zA-Z]*[rR]|--recursive)", "no recursive rm"),
    (r"_common\.py", "tools/_common.py is the repo's shared code (a symlink): never change it"))]


def fixed_tools(robot):
    """Perception and stop tools shared by S1 and both S2 roles on this robot."""
    return FIXED_TOOLS + (("listen",) if audio.supported(robot) else ())


def server_tools(root, python, expr):
    """Query the active library in a separate process using the tool server's interpreter."""
    code = f"import json; from tool_server import lookup, mcp_server; print(json.dumps({expr}))"
    env = {**os.environ, "COHERE_TOOLS_ROOT": str(root), "PYTHONPATH": ""}
    out = subprocess.run([python, "-c", code], cwd=REPO, env=env,
                         capture_output=True, text=True, timeout=120, check=True)
    return json.loads(out.stdout.splitlines()[-1])


def interpreters(*pythons):
    """Return interpreter directories, including the targets of virtual environment links."""
    exes = [Path(p).absolute() for p in (sys.executable, *pythons) if p]
    return {Path(os.path.realpath(d)) for e in exes for d in (e.parents[1], Path(os.path.realpath(e)).parents[1])}


def view(show=(), hide=(), write=(), blank=()):
    """Apply mounts from parents to children, exposing only the requested exceptions."""
    ops = [("--tmpfs", HOME), *(("--ro-bind", p) for p in show), *(("--tmpfs", p) for p in hide),
           *(("--bind", p) for p in write), *((BLANK, p) for p in blank)]
    ops = [(op, Path(p).absolute()) for op, p in ops if os.path.exists(p)]
    return sorted(ops, key=lambda op: len(op[1].parts))             # stable: same depth, same order


def jail(ops, *options):
    """bubblewrap's argv (up to the command) for the file system ``ops`` (``view``; HOME: an empty directory; what
    it hides: empty and read-only, /tmp and /run aside) and ``options``."""
    home = os.environ.get("HOME", "")
    return [BWRAP, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
            *(x for op, p in ops for x in ((op, str(p)) if op == "--tmpfs" else ("--dev-bind", "/dev/null", str(p))
                                           if op == BLANK else (op, str(p), str(p)))),
            *(("--dir", home) if home.startswith(f"{HOME}/") else ()),
            *(x for op, p in ops if op == "--tmpfs" and p not in (HOME, *SCRATCH_DIRS)
              for x in ("--remount-ro", str(p))),
            *options, "--die-with-parent"]


def offline_view(writable=(), readable=(), pythons=()):
    """Keep device state and the user home out of the isolated review environment."""
    return view([REPO, *interpreters(*pythons), *readable], [Path("/tmp"), Path("/run"), runtime()],
                writable)


def reaches(ops, path):
    """Does reading / searching ``path`` (resolved) reach what a sandbox's file system ``ops`` hides (/tmp and /run
    aside: private there, not secret here)?"""
    hidden = [p for op, p in ops if op in ("--tmpfs", BLANK) and p not in SCRATCH_DIRS]
    covering = [(op, p) for op, p in ops if path.is_relative_to(p)]
    return bool(covering) and covering[-1][1] in hidden or any(p.is_relative_to(path) for p in hidden)


def fetch_refused(url):
    """Why the writer's WebFetch of ``url`` is refused, or None: it runs in the CLI, outside any sandbox, so it may
    reach only the public web, as the writer's Bash through the egress proxy (egress.public)."""
    u = urllib.parse.urlsplit(str(url or ""))
    try:
        port = u.port or {"https": 443, "http": 80}.get(u.scheme)
    except ValueError:
        return WEB_ONLY
    return None if u.scheme in ("http", "https") and u.hostname and public(u.hostname, port) else WEB_ONLY


def deny(reason):
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                   "permissionDecisionReason": reason}}


ALLOW = {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow"}}
BWRAP = shutil.which("bwrap")        # Bash runs in it (Gate.sandboxed), the tools check too
HOME = Path("/home")                 # emptied in a sandbox but for what it needs (``view``)
SCRATCH_DIRS = (Path("/tmp"), Path("/run"))
BLANK = "blank"                      # a ``view`` op: the file reads as empty (/dev/null bound over it)
REPO_DOCS = ("README.md", "DESIGN.md", "*.svg")   # the repo's top-level architecture docs: hidden from S1
SANDBOX_TAG = " /bin/bash -c "
# Keep the queue key in the environment, including when a CLI adds credentials to its child's environment.
SHELL_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "COHERE_QUEUE_KEY",
             "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
CLEAN_SHELL = ("import os, sys; allowed=set(sys.argv[1].split(',')); "
               "os.execve(sys.argv[2], sys.argv[2:], {k:v for k,v in os.environ.items() if k in allowed})")


def unwrap(command):
    """The command S1 wrote, from the sandboxed one the hook sent on (the logs show what S1 wrote)."""
    return shlex.split(command)[-1] if SANDBOX_TAG in command and command.startswith(str(BWRAP)) else command


class Gate:
    """``check(role, tool, args)`` -> reason to deny, or None.  The orchestrator sets ``phase``."""

    def __init__(self, root, phase="", robot=None, fleet=None):
        self.root = Path(root).resolve()
        self.skills, self.logs = self.root / library.SKILLS, self.root / "logs"
        peers = [Path(fleet).resolve(), *(p.resolve() for p in (Path(fleet) / "robots").iterdir())] if fleet else []
        self.all_skills = [self.skills] + [p / library.SKILLS for p in peers if p != self.root]   # a fleet: every copy
        self.all_logs = [self.logs] + [p / "logs" for p in peers if p != self.root]
        self.robot = robot                     # this run's robot: S1's Bash gets it as COHERE_ROBOT, so a tool run there
                                               # defaults to it and refuses another (tools._common.pick_robot); a
                                               # command naming another is flagged here, not refused
        self.phase = phase

        self.python = None                     # S1's interpreter (config tools_python): $COHERE_PYTHON in its Bash
        self.on_deny = None                    # callable(role, hook input, reason), e.g. Logger.denied
        self.on_flag = None                    # callable(role, reason, tool_use_id): S1 Bash blacklist hit (allowed)
        self.records = None                    # the writer's / reviewer's gate (its root: the writer's copy): the
                                               # run's root, readable in their sandbox wherever it is
        self.token = None                      # the robot's device token file (Orchestrator.attach: the daemon's),
                                               # the one S1's sandbox shows: its tools need it for the daemon
        self.cwds = {}                         # {role: its session's cwd} where it is not the root (a writer lane)
        self.egress = None                     # a writer lane's: the egress proxy's socket (egress.serve): the
                                               # writer's Bash reaches the public web through it

    def check(self, role, tool, args):
        if tool.startswith(TOOLS_MCP):
            name = tool[len(TOOLS_MCP):]
            if self.phase in QUIET or role in (WRITER, REVIEWER):
                return f"no robot tools in the {self.phase} phase"
            if name == "finish_session":
                return "finish_session is reserved for the human"
            if name == "listen" and not audio.supported(self.robot):
                return "no microphone configured for this robot"
            if role == S1 or name in fixed_tools(self.robot):
                return None
            return f"{name} is for S1 only. Send the step to S1 with send_to_s1."
        if tool.startswith("mcp__bus__") or (tool.startswith("mcp__ctl__") and self.phase not in QUIET):
            return f"{tool} is not available" if role in (S1, WRITER, REVIEWER) else None   # S1: neutral
        if tool.startswith("mcp__goal__"):                     # done: S1's one way upstream, robot phases
            return None if role == S1 and self.phase not in QUIET else f"{tool} is not available"
        if tool.startswith("mcp__ctl__"):
            return None                                        # phase_done in write / review
        if tool in WEB_TOOLS:                                  # the writer's WebFetch: the CLI's, unsandboxed
            if role == S1 or (role == WRITER and tool == "WebSearch"):
                return None
            return fetch_refused(args.get("url")) if role == WRITER else f"{tool} is for S1 and the writer only"
        if tool == "Bash":
            if role in (WRITER, REVIEWER):                     # only in its sandbox (hook): no way to the robot
                return None if BWRAP else "Bash needs its sandbox (bubblewrap), which is not installed here"
            if role != S1:
                return "Bash is for S1 only"
            if not BWRAP:
                return "Bash requires bubblewrap"
            return self.check_bash(str(args.get("command", "")), BASH_DENY)   # BASH_FLAGS hits: flagged in hook()
        path = args.get("file_path") or args.get("notebook_path") or args.get("path")
        if tool in EDIT_TOOLS:
            return self.check_write(role, path) or self.check_card(tool, path, args)
        if tool in READ_TOOLS:
            if tool == "Glob" and ".." in Path(str(args.get("pattern") or "")).parts:
                return GLOB_UP                                 # where it lists: ``listing``
            if self.sees(self.listing(path, args.get("pattern")) if tool == "Glob" else path, library.AGY_ROOT):
                return AGY_OWN                                 # agy's homes, every role (its sandbox shows agy its own)
            if role == "A.s2":
                target = self.listing(path, args.get("pattern")) if tool == "Glob" else path
                return None if self._resolve(target).is_relative_to(self.root) or self.s2_file(target) else HIDDEN
            if tool == "Glob":
                return None
            if role == "B.s2":                                 # it only solves: its skill file and its pictures
                return "B may not Grep while solving (Glob and Read are fine)" if tool == "Grep" else \
                    None if self.s2_file(path) else SOLVE_READ
            if role == S1 and self.foreign_skills(path):      # any copy of skills/ in a fleet: no other agent named
                return S1_SKILLS
            if role == S1 and any(self.sees(path, logs) for logs in self.all_logs):
                return None if self.queue_file(path) else "logs/ is off limits"   # its queue reports
            if role == S1 and self.inside(path, self.skills):  # its own files there (foreign_skills: the rest)
                return None
            return self.hidden(role, path)                     # S1, the writer, the reviewer: as their Bash sandbox
        return None if tool in FREE_TOOLS else f"{tool} is not available"

    def notes(self, role):
        """{tool: the restriction the gate puts on it for ``role``}: added to the tool's description in a catalog the
        orchestrator writes (Codex); Claude's built-in descriptions stay as they are, its refusal says the same."""
        return {"Read": SOLVE_READ} if role == "B.s2" else {}

    def listing(self, path, pattern):
        """Where a Glob of ``pattern`` under ``path`` lists: the path joined with the pattern's leading directories up
        to the first wildcard -- an absolute pattern leaves the path; one with '..' is refused (both backends' Glob)."""
        lead = []
        for part in Path(str(pattern or "")).parts:
            if any(c in part for c in "*?[{"):
                break
            lead.append(part)
        return str(Path(path or self.root, *lead))

    def _resolve(self, path):
        p = Path(path or self.root)
        return (p if p.is_absolute() else self.root / p).resolve()

    def inside(self, path, base):                    # resolved: '..' and symlinks cannot escape
        return bool(path) and self._resolve(path).is_relative_to(base)

    def picture(self, p, role, skills=None):
        """One of ``role``'s pictures skills/images/<prefix>* (``p`` resolved)?"""
        return p.parent == (skills or self.skills) / "images" and p.name.startswith(PICTURES[role])

    def skill_file(self, path):
        """A file of skills/ the writer keeps (in its copy): s2_skill.md, a skill card, S1's or S2's pictures."""
        p = self._resolve(path) if path else None
        return bool(path) and (p == self.skills / S2_SKILL or self.card(p) or self.picture(p, S1)
                               or self.picture(p, "B.s2"))

    def s2_file(self, path):
        """s2_skill.md or one of its pictures skills/images/s2_* (in a fleet: of any copy of skills/)?"""
        p = self._resolve(path) if path else None
        return bool(path) and any(p == s / S2_SKILL or self.picture(p, "B.s2", s) for s in self.all_skills)

    def hidden(self, role, path):
        """Does reading / searching ``path`` (default the root) reach what ``role``'s Bash sandbox hides (``view``) or
        /proc (other processes' environments)?  -> why, or None.  The tool-results/ of the role's own sessions (the CLI
        parks a large result there for the model to Read) stay readable."""
        p, own = self._resolve(path), transcripts(Path(self.cwds.get(role, self.root)).resolve())
        if role == S1 and p.is_relative_to(REPO / "runs") and not p.is_relative_to(self.root):
            return HIDDEN
        if p.is_relative_to(own) and "tool-results" in p.relative_to(own).parts:
            return None
        return HIDDEN if self.sees(path, Path("/proc")) or reaches(self.view(role), p) else None

    def view(self, role):
        """Expose the current robot state, run tools and S1's own cards and queue reports.
        Reviewers and writers have a separate view without the device runtime.
        """
        tools = self.root / "tools"
        if role in (WRITER, REVIEWER):
            writable = [p for p in (tools, self.skills, self.root / library.PACKAGES) if p.is_dir()] \
                if role == WRITER else []
            return offline_view(writable, [p for p in (self.root, self.records,
                                                       role == WRITER and self.egress and self.egress.parent) if p],
                                [self.python])
        state = runtime() / f"{self.robot}.json"
        inputs = []
        if mesh_dir := os.environ.get("COHERE_MESH_DIR"):
            inputs.append(Path(mesh_dir).expanduser().resolve())
        return view([REPO, state, *inputs, Path("/run/systemd/resolve"),
                     *interpreters(self.python), self.root, *([self.token] if self.token else []),
                     self.skills / CARDS, *self.skills.glob("images/s1_*"), *self.queues()],
                    [Path("/tmp"), Path("/run"), runtime(), REPO / "runs", REPO / "coevolve",
                     self.skills, self.logs, *(git for git in (self.root / ".git", REPO / ".git") if git.is_dir())],
                    [tools / ".scratch", runtime() / "tool_runs"], [p for doc in REPO_DOCS for p in REPO.glob(doc)])

    def card(self, p):
        """A skill card skills/s1_skills/<name>.md (``p`` resolved)?"""
        return p.parent == self.skills / CARDS and p.suffix == ".md"

    def queues(self):
        """The queue directories S1 may read: logs/<episode>/queue/ of the last ``QUEUES`` episodes (the reports and
        pictures an older clear's stubs, or a compaction's summary, can still name; each its own bind in S1's sandbox,
        whose command has a size limit)."""
        return sorted(self.logs.glob("*/queue"))[-QUEUES:]

    def queue_file(self, path):
        """In one of ``queues``?"""
        return bool(path) and any(self._resolve(path).is_relative_to(q) for q in self.queues())

    def sees(self, path, base):
        """Does reading / searching ``path`` (default the root) reach into ``base``?"""
        p = self._resolve(path)
        return base.is_relative_to(p) or p.is_relative_to(base)

    def foreign_skills(self, path):
        """S1: does reading / searching ``path`` (default the root) reach into skills/ -- this root's or, in a fleet,
        any other copy -- beyond S1's own files (s1_skills/, images/s1_*)?"""
        p = self._resolve(path)
        for skills in self.all_skills:
            if skills.is_relative_to(p):
                return True                       # skills/ itself, or a directory above it
            if p.is_relative_to(skills) and p.relative_to(skills).parts[:1] != (CARDS,) and \
                    not self.picture(p, S1, skills):
                return True
        return False

    def check_write(self, role, path):
        tools = self.root / "tools"
        if role == S1:
            return None if self.inside(path, tools / ".scratch") else SCRATCH_ONLY
        if role != WRITER:                                 # A, B (the writer keeps s2_skill.md), the reviewer
            return READ_ONLY
        if self.skill_file(path):
            return None
        if path and self._resolve(path) == (tools / "_common.py").resolve():
            return "tools/_common.py is protected: it is the repo's shared code (a symlink), not this experiment's"
        if self.inside(path, tools):
            return None                                 # its copy's tools/ (checked and reviewed before the merge)
        return (f"the writer may write only skills/{S2_SKILL}, skills/{CARDS}/<name>.md, skills/images/s1_* and "
                "s2_*, and tools/ (not _common.py)")

    def check_card(self, tool, path, args):
        """A skill card stays a well-formed card (lookup.read_card) or becomes empty (deleted at the episode's end)."""
        p = self._resolve(path)
        if not self.card(p):
            return None
        old = p.read_text() if p.exists() else ""
        if tool == "Write":
            new = args.get("content", "")
        elif tool == "Edit" and args.get("old_string", "") in old:
            new = old.replace(args.get("old_string", ""), args.get("new_string", ""),
                              -1 if args.get("replace_all") else 1)
        else:
            return None                                     # the tool itself reports a missing old_string
        from tool_server.lookup import read_card
        if not new.strip():
            return None                                     # a deletion
        try:
            read_card(p, new)
        except ValueError as error:
            return (f"{p.name} would not be a valid skill card: {error}. A card: a line ---, `name: {p.stem}`, "
                    "`when: <one sentence: the situation it applies to>`, a line ---, then the body; to delete it, "
                    "Write it empty")
        return None

    def check_bash(self, command, entries=None):
        """-> the first blacklist entry the command hits, or None.  Default: the flag-only list + other robots."""
        for pattern, why in (BASH_FLAGS if entries is None else entries):
            if pattern.search(command):
                return f"Bash blacklist: {why}"
        if entries is not None:
            return None
        other = sorted({m for m in re.findall(r"\brobot\d+\b", command) if m != self.robot})
        return f"Bash blacklist: this run controls {self.robot} only (named {', '.join(other)})" if other else None

    def sandboxed(self, command, role=S1):
        """``command`` inside bubblewrap, on ``view(role)``'s file system.  S1: the network and the process table stay
        (the robot daemon is on localhost; its tools check that the daemon's pid is alive; another process's /proc
        root and environ stay unreadable: bwrap's user namespace holds no capability over the host's processes);
        COHERE_ROBOT = this run's robot.  The writer and the reviewer: ``offline_view`` with ``--unshare-all`` (no network,
        no host socket, no other process), an environment of its own (no COHERE_ROBOT, no host proxy); the
        writer's, in a lane with ``egress``: the public web through the egress proxy (egress.FORWARD at
        HTTPS_PROXY / HTTP_PROXY).  Python: ``python_env``."""
        (self.root / "tools/.scratch").mkdir(parents=True, exist_ok=True)
        (runtime() / "tool_runs").mkdir(parents=True, exist_ok=True)
        python, out = self.python_env(role), role == WRITER and self.egress     # the writer's way out: FORWARD
        if role in (WRITER, REVIEWER):
            env = {**{k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ}, **python,
                   **(proxy_env() if out else {})}
            argv = jail(self.view(role), "--unshare-all",
                        "--clearenv", *(x for k, v in env.items() for x in ("--setenv", k, str(v))))
        else:
            if self.robot:
                python["COHERE_ROBOT"] = self.robot
                if os.getenv("COHERE_BACKENDS_FILE") or os.getenv("COHERE_BACKEND_JSON"):
                    from robot.backend import backend_config
                    python["COHERE_BACKEND_JSON"] = json.dumps({self.robot: backend_config(self.robot)})
            if mesh_dir := os.getenv("COHERE_MESH_DIR"):
                python["COHERE_MESH_DIR"] = str(Path(mesh_dir).expanduser().resolve())
            python["COHERE_RUNTIME_DIR"] = str(runtime())
            argv = jail(self.view(role), *(x for k, v in python.items() for x in ("--setenv", k, v)))
        argv.append("--")
        if out:
            argv += [PYTHON, "-I", "-c", FORWARD, str(PORT), str(self.egress)]
        elif role == S1:
            argv += [sys.executable, "-I", "-S", "-c", CLEAN_SHELL, ",".join((*SHELL_ENV, *python))]
        return shlex.join(argv) + SANDBOX_TAG + shlex.quote(command)

    def python_env(self, role):
        """Import the active copy first. Only the writer can import temporary pip installs."""
        env = {"PYTHONPATH": os.pathsep.join(map(str, (self.root, REPO)))}
        if self.python:
            env["COHERE_PYTHON"] = str(self.python)
        if role == WRITER:
            area = self.root / library.PACKAGES
            env["PYTHONPATH"] += os.pathsep + str(library.SITE)
            env["COHERE_PACKAGES"] = str(area)
            env.update(PATH=f"{library.SITE}:{area / 'bin'}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                       PIP_PREFIX=str(area), PIP_CONSTRAINT=str(area / library.PINNED), PIP_NO_CACHE_DIR="1",
                       PIP_DISABLE_PIP_VERSION_CHECK="1")
        return env

    def hook(self, role):
        async def pre_tool_use(data, tool_use_id=None, context=None):
            tool, args = data.get("tool_name", ""), data.get("tool_input") or {}
            reason = await asyncio.to_thread(self.check, role, tool, args) if tool == "WebFetch" else \
                self.check(role, tool, args)                  # a DoH lookup (fetch_refused): off the loop
            if reason and self.on_deny:
                self.on_deny(role, data, reason)
            flag = not reason and tool == "Bash" and self.check_bash(str(args.get("command", "")))
            if flag and self.on_flag:
                self.on_flag(role, flag, tool_use_id or data.get("tool_use_id"))
            if reason:
                return deny(reason)
            if tool == "Bash" and role in (S1, WRITER, REVIEWER) and BWRAP:
                return {"hookSpecificOutput": {**ALLOW["hookSpecificOutput"], "updatedInput": {
                    **args, "command": self.sandboxed(str(args.get("command", "")), role)}}}
            return ALLOW
        return pre_tool_use


def unsandboxed(args):
    if isinstance(args, dict) and isinstance(args.get("command"), str):
        return {**args, "command": unwrap(args["command"])}
    return args


def _image_ext(value, b64):
    media = str(value.get("mimeType") or (value.get("source") or {}).get("media_type") or "").lower()
    if "png" in media:
        return ".png"
    try:
        head = base64.b64decode(b64[:32] + "====")
    except Exception:                                         # noqa: BLE001
        head = b""
    return ".png" if head.startswith(b"\x89PNG\r\n\x1a\n") else ".jpg"


def _label_from_prev_text(texts):
    if not texts:
        return ""
    prev = texts[-1].strip()
    if re.fullmatch(r"cam_\w+", prev):
        return prev
    if m := re.fullmatch(r"\[after_motion\s+([\w.-]+)\]", prev):
        return f"after_motion_{re.sub(r'[^0-9A-Za-z_-]+', '_', m.group(1)).strip('_')}"
    if m := re.fullmatch(r"#\d+\s+([\w.-]+)\s+cameras", prev):
        return "cameras"
    return ""


def _walk(value, texts, images):
    """Collect text and (label, base64 image, ext) from a tool response of any shape."""
    if isinstance(value, str):
        texts.append(value)
    elif isinstance(value, list):
        for item in value:
            _walk(item, texts, images)
    elif isinstance(value, dict):
        if value.get("type") == "image":
            data = value.get("data") or (value.get("source") or {}).get("data")
            if data:
                images.append((_label_from_prev_text(texts), data, _image_ext(value, data)))
        elif value.get("type") == "text":
            texts.append(str(value.get("text", "")))
        elif "content" in value:
            _walk(value["content"], texts, images)
        else:
            texts.append(json.dumps(value, ensure_ascii=False, default=str))
    elif value is not None:
        texts.append(str(value))


async def compact_session(client, on_result):
    """``/compact`` a connected session -> (its compact_metadata, None: no compact boundary; the result's error subtype
    or None); its ResultMessage to ``on_result``."""
    info = error = None
    await client.query("/compact")
    async for msg in client.receive_response():
        if isinstance(msg, SystemMessage) and msg.subtype == "compact_boundary":
            info = (msg.data or {}).get("compact_metadata")
        elif isinstance(msg, ResultMessage):
            on_result(msg)
            error = msg.subtype if msg.is_error else None
    return info, error


def went_through(data, text):
    """Did a tools call succeed?  No error from the CLI or the server (isError) and none in its result: no non-null
    "error" / "error_code" -- nor, in the results of old, "ok": false."""
    response = data.get("tool_response")
    if "error" in data or (isinstance(response, dict) and (response.get("isError") or response.get("is_error"))):
        return False
    return bool(text.strip()) and not re.search(r'"(?:error|error_code)":\s*(?!\s|null)|"ok":\s*false', text)


def last(path, key):
    """``key`` of the last complete line of a JSONL file, else 0."""
    try:
        lines = Path(path).read_bytes().splitlines()
    except OSError:
        return 0
    for line in reversed(lines):
        try:
            return json.loads(line).get(key) or 0
        except ValueError:
            continue
    return 0


class Logger:
    """Append tool calls, reports and observation references to the current episode log.
    The writer appends to the last episode in its cycle.
    ``on_fail(tool, text)``: an S1 robot tool's result with an error_code (the recommender's trigger)."""

    def __init__(self, episode_dir, on_stop=None, trim=2000, on_fail=None):
        self.dir = Path(episode_dir)

        (self.dir / "images").mkdir(parents=True, exist_ok=True)
        self.phase, self.sender, self.on_stop, self.trim, self.on_fail = "", None, on_stop, trim, on_fail
        self.n, self.seq = last(self.dir / "calls.jsonl", "n"), last(self.dir / "messages.jsonl", "seq")
        self.flags = {}                                       # tool_use_id -> Bash blacklist hit


    def stamp(self, role):
        return {"phase": self.phase, "role": role, "for": self.sender if role == S1 else None}

    def log(self, role, data, tool_use_id=None):
        self.n += 1
        tool_use_id = tool_use_id or data.get("tool_use_id")
        texts, images = [], []
        _walk(data.get("tool_response", data.get("error")), texts, images)
        tool = data.get("tool_name", "")
        fallback_label = re.sub(r"[^0-9A-Za-z_-]+", "_", tool[len(TOOLS_MCP):]).strip("_") if tool.startswith(TOOLS_MCP) else ""
        saved = []
        for i, (label, b64, ext) in enumerate(images):
            tag = label or fallback_label
            name = f"images/{self.n:05d}-{i}{'-' + tag if tag else ''}{ext}"
            (self.dir / name).write_bytes(base64.b64decode(b64))
            saved.append(name)
        text = "\n".join(texts)
        match = re.search(r'"error_code":\s*"([A-Z_]+)"', text)
        line = {"n": self.n, "time": round(time.time(), 3), **self.stamp(role), "tool": tool,
                "tool_use_id": tool_use_id, "input": unsandboxed(data.get("tool_input")), "result": text[:self.trim],
                "error_code": match.group(1) if match else None, "failed": "error" in data, "images": saved,
                "flag": self.flags.pop(tool_use_id, None), **({"dropped": True} if data.get("dropped") else {})}
        with open(self.dir / "calls.jsonl", "a") as f:
            f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
        if saved and tool_use_id:
            self.message(role, {"images": saved, "tool_use_id": tool_use_id})
        if tool.startswith(TOOLS_MCP) and self.on_stop:
            if line["error_code"] in STOP_CODES:
                self.on_stop(line["error_code"])
            elif tool == TOOLS_MCP + "emergency_stop" and went_through(data, text):
                self.on_stop(EMERGENCY_STOP)                 # the session is over: stop the loop now, not at the next ping
        if role == S1 and line["error_code"] and tool.startswith(TOOLS_MCP) and self.on_fail:
            self.on_fail(tool[len(TOOLS_MCP):], text)
        return line

    def message(self, role, record):
        """One line to ``messages.jsonl`` (SDK messages, bus reports, inbound messages, saved images)."""
        self.seq += 1
        line = {"seq": self.seq, "time": round(time.time(), 3), **self.stamp(role), **record}
        with open(self.dir / "messages.jsonl", "a") as f:
            f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")


    def flagged(self, role, reason, tool_use_id):
        """Keep a flag with the matching tool invocation for the audit log."""
        self.flags[tool_use_id] = reason
        self.message(role, {"flag": reason, "tool_use_id": tool_use_id})

    def denied(self, role, data, reason):
        self.log(role, {**data, "tool_response": f"DENIED by gate: {reason}", "error": reason})

    def hook(self, role):
        async def post_tool_use(data, tool_use_id=None, context=None):
            self.log(role, data, tool_use_id)
            return {}
        return post_tool_use
