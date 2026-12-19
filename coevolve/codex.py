"""OpenAI Codex backend of a coevolve role: ``CodexClient`` stands in for ClaudeSDKClient.

One ``codex app-server`` process (stdio JSON-RPC) per client, every built-in that executes or reaches out disabled and
no execution environment.  A thread's tools and instructions are fixed when it starts, so the model gets ONE dynamic
tool ``cohere {name, args}``, and a developer message carries the system prompt (with coevolve/manuals/codex.md: how to
call tools here) and the tool catalog (``inject``: in full on a new thread -- full description + schema for the core
tools only, one line for the rest, ``describe`` gives the rest --, later only what changed).  A long thread is
cleared into a new one (``clear_context``, context.py).
Every call runs here, in the orchestrator: through Gate.hook (deny -> error result; S1's Bash runs the gate's bwrap
command), then the role's MCP servers (in-process ctl / bus / mem, stdio tools) or the file tools, logged through
Logger.hook.  Events come out as claude_agent_sdk messages: SystemMessage "init" at each turn start -- also when a
query joins the running turn (Codex steering: the turn takes it in, nothing is left for a next turn) --, Assistant /
UserMessage per agent message and tool call, ResultMessage at the turn end (session_id = the thread id, no USD cost).
The model's built-ins are cut down by a model catalog override (CATALOG_OVERRIDES) to code mode's exec / wait; its exec
scripts (JavaScript calling tools.cohere) are logged from the thread's transcript file ({"exec": code} in messages.jsonl).
The recommender is text-only: a private cwd, no tools, the current catalog prompt in full on every connection.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import difflib
import fnmatch
import json
import os
from pathlib import Path
import re
import shutil
import signal
import tempfile
import time

from claude_agent_sdk import (AssistantMessage, ResultMessage, SystemMessage, TextBlock, ToolResultBlock,
                              ToolUseBlock, UserMessage)

from . import context

DISABLE = ("shell_tool", "unified_exec", "apps", "plugins", "hooks", "multi_agent", "multi_agent_v2", "browser_use",
           "browser_use_external", "computer_use", "image_generation", "view_image", "in_app_browser", "skill_search",
           "tool_suggest", "goals", "sleep_tool", "memories", "shell_snapshot", "workspace_dependencies")
CONFIG = ('mcp_servers={}', 'project_doc_max_bytes=0', 'skills.bundled.enabled=false',
          'include_permissions_instructions=false', 'include_environment_context=false',
          'include_apps_instructions=false', 'include_collaboration_mode_instructions=false',
          'permissions.cohere.filesystem={"/"="deny"}', 'permissions.cohere.network.enabled=false', 'default_permissions="cohere"')
# Example prompts
BASE = ("You work inside a robot-learning orchestrator. Your role's instructions and the tools you may call come "
        "as developer messages: in full when the thread starts, later only what changed. Call a tool only through the "
        "function `cohere` with the tool's name and its arguments object: cohere(name=..., args={...}).")
TEXT_BASE = ("Follow the latest developer message. Its catalog replaces any earlier catalog. "
             "You have no tools. Reply with JSON only.")
COHERE = {"type": "function", "name": "cohere", "description": "Call a tool of the latest tool catalog (developer message).",
       "inputSchema": {"type": "object", "required": ["name", "args"],
                       "properties": {"name": {"type": "string"}, "args": {"type": "object"}}}}
SKIP = {".git", "__pycache__"}       # never listed or searched
# In the catalog with description + schema (config codex.core_tools, the same list; the rest one line each)
CORE_TOOLS = ("Read", "Write", "Edit", "Glob", "Grep", "Bash", "observe", "queue", "move_to_pose", "gripper",
              "reachable", "measure_3d", "status", "lookup", "phase_done", "send_to_s1", "send_to_b", "done", "listen")
DESCRIBE = "describe"                # cohere(name="describe", args={"names": [...]}): answered here, no MCP call
INJECTED = "logs/codex_injected.json"   # {role: {thread, prompt, tools}}: what the role's thread was last given
CANCELLED = ("cancelled: Codex dropped the call before its result (its exec cell or the turn ended), the model saw "
             "none; ")                                 # + KILLED (bash) / NOT_RUN (run)
KILLED, NOT_RUN = "its command was killed", "it was not run"
ABANDONED = "cancelled: no result -- the session closed before the call finished; what it started may still happen"
DRAIN_S = 30                         # disconnect: the calls still running (not Bash: killed) get this long to end
PROXY_KEYS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")
TRIM = 30000                         # Bash output kept (chars)
IMAGES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
STR, INT, BOOL = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
# The model catalog, not the feature flags, switches on built-ins (--disable multi_agent_v2 etc. change nothing; probed
# Codex catalog): multi_agent_version "v2" = the `collaboration` namespace (spawn_agent,
# send_message, ...) plus two developer messages (<multi_agent_role>, <multi_agent_mode>);
# experimental_supported_tools = clock, literature_search_query, request_user_input_async, ...; apply_patch_tool_type
# "freeform" = apply_patch.  Set on every entry of a copy of $CODEX_HOME/models_cache.json (model_catalog_json), the
# model keeps exec + wait (code mode: every nested tools.cohere call still comes here) and request_user_input (listen()
# answers it "unsupported").
CATALOG_OVERRIDES = {"multi_agent_version": "disabled", "experimental_supported_tools": [],
                     "apply_patch_tool_type": None}


def _schema(required, **properties):
    return {"type": "object", "properties": properties, "required": list(required)}


FILE_TOOLS = {   # the Claude built-ins a role may have (options.tools), run here; arguments as Claude Code's
    "Read": ("Read a file: text with line numbers (offset = first line, limit = number of lines, default 2000); a "
             ".jpg / .png comes back as the image.", _schema(["file_path"], file_path=STR, offset=INT, limit=INT)),
    "Write": ("Write a file, replacing its content.", _schema(["file_path", "content"], file_path=STR, content=STR)),
    "Edit": ("Replace old_string by new_string in a file; old_string must occur exactly once unless replace_all.",
             _schema(["file_path", "old_string", "new_string"], file_path=STR, old_string=STR, new_string=STR,
                     replace_all=BOOL)),
    "Glob": ("Files matching a glob pattern (e.g. **/*.md) under path (default: the working directory), newest "
             "first.", _schema(["pattern"], pattern=STR, path=STR)),
    "Grep": ("Search file contents for a regular expression under path (a file or a directory, default: the working "
             "directory); glob filters file names; output_mode files_with_matches (default), content (path:line:text) "
             "or count.", _schema(["pattern"], pattern=STR, path=STR, glob=STR, head_limit=INT, **{"-i": BOOL},
                                  output_mode={"enum": ["files_with_matches", "content", "count"]})),
    "Bash": ("Run a bash command in the working directory: its output (stdout and stderr) and exit code; timeout in "
             "ms (default 120000, max 600000).", _schema(["command"], command=STR, timeout=INT, description=STR)),
}


def text(value):
    return [{"type": "text", "text": value}]


def kill(proc):
    """A Bash and all it started (its own process group)."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)


def _is_opening_item(item):
    """Items a fresh Codex thread provides itself (base developer instructions and our injected phase catalog)."""
    if not isinstance(item, dict):
        return False
    if item.get("type") == "additional_tools":
        return True
    if item.get("type") == "message" and item.get("role") == "developer":
        return True
    return False


def find_transcript(thread_id, codex_home=None):
    """Latest Codex transcript JSONL file for ``thread_id`` under ``$CODEX_HOME/sessions`` (default ``~/.codex``)."""
    if not thread_id:
        return None
    home = Path(codex_home or os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    sessions = home / "sessions"
    if not sessions.is_dir():
        return None
    hits = list(sessions.rglob(f"*-{thread_id}.jsonl"))
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def catalog_models(codex_home=None):
    """Every Codex role needs a usable catalog to restrict built-in tools."""
    home = Path(codex_home or os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    path = home / "models_cache.json"
    try:
        models = json.loads(path.read_text())["models"]
        if not isinstance(models, list) or not models or not all(
                isinstance(m, dict) and isinstance(m.get("slug"), str) and m["slug"].strip() for m in models):
            raise ValueError("expected a nonempty list of models with slugs")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(f"cannot restrict Codex tools: invalid or unreadable catalog {path}: {error}") from None
    return models


def model_catalog(directory, codex_home=None, *, text_only=False):
    """Write the restricted catalog used by a single app-server process."""
    overrides = CATALOG_OVERRIDES
    if text_only:
        overrides = {**overrides, "tool_mode": "direct", "shell_type": "disabled", "node_repl_disabled": True,
                     "supports_search_tool": False}
    models = [{**m, **overrides} for m in catalog_models(codex_home)]
    path = Path(directory) / "model_catalog.json"
    path.write_text(json.dumps({"models": models}))
    return path


def transcript_items(transcript_path):
    """Model-visible conversation items from a Codex transcript JSONL, after the latest compaction if any."""
    lines = [json.loads(line) for line in Path(transcript_path).read_text(errors="replace").splitlines() if line.strip()]
    comp = [i for i, e in enumerate(lines) if e.get("type") == "compacted"]
    if comp:
        head = (lines[comp[-1]].get("payload") or {}).get("replacement_history") or []
        tail = [e["payload"] for e in lines[comp[-1] + 1:] if e.get("type") == "response_item"]
        return [x for x in head if not _is_opening_item(x)] + [x for x in tail if not _is_opening_item(x)]
    return [e["payload"] for e in lines if e.get("type") == "response_item" and not _is_opening_item(e["payload"])]


def first_sentence(text):
    text = " ".join(str(text or "").split())
    return (re.match(r"(.+?[.!?])(?:\s|$)", text) or re.match(r"(.*)", text)).group(1)


def entry(name, description, schema, full=True):
    """A tool in the catalog: full (description + JSON schema), or one line: name — first sentence — parameters."""
    if full:
        return f"### {name}\n{description}\nParameters (JSON Schema): {json.dumps(schema, ensure_ascii=False)}"
    params = ", ".join((schema or {}).get("properties") or {}) or "none"
    return f"- {name} — {first_sentence(description)} — params: {params}"


def changed_lines(old, new):
    """The prompt lines removed / added from ``old`` to ``new`` (difflib), blank ones left out."""
    diff = list(difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0))[2:]
    return ([line[1:] for line in diff if line[:1] == "-" and line[1:].strip()],
            [line[1:] for line in diff if line[:1] == "+" and line[1:].strip()])


class RPCError(Exception):
    def __init__(self, error):
        super().__init__(error.get("message") or json.dumps(error))
        self.code = error.get("code")


class CodexClient:
    """``codex app-server`` as one role's session, with what the orchestrator uses of ClaudeSDKClient."""

    def __init__(self, options, gate, logger, role, config):
        self.options, self.gate, self.logger, self.role = options, gate, logger, role
        self.text_only = role == "recommender"
        self.workdir = None
        self.config = config or {}
        self.settings = self.config.get("codex") or {}
        self.root = Path(options.cwd).resolve()
        self.messages, self.pending, self.seq = asyncio.Queue(), {}, 0
        self.servers, self.catalog, self.tasks, self.server_notes = {}, {}, set(), []
        self.thread = self.turn = self.model = self.usage = self.before = None
        self.proc = self.reader = self.holder = self.closing = None
        self.answer, self.began, self.injected, self.capped = "", time.monotonic(), False, False
        self.calls = 0                              # tool calls in the running turn (max_turns, per turn as the CLI's)
        self.open = {}                              # callId -> the task of a call not answered yet (Codex may drop it)
        self.dropped, self.procs = set(), {}        # calls Codex dropped (``drop``); callId -> its running Bash
        self.transcript, self.offset = None, 0         # the thread's transcript file and how far its exec scripts are logged
        self._common = {}

    # -- the ClaudeSDKClient interface ---------------------------------------------------------------------------
    def model_params(self, catalog):
        """The recommender needs its own model with tools disabled. Other roles can fall back to codex.model."""
        known = [m["slug"] for m in json.loads(catalog.read_text())["models"]]
        model, tier = self.options.model, self.settings.get("service_tier")
        if self.text_only:
            tier = self.settings.get("recommendation_tier")
            model = model or known[0]
        elif model not in known:
            model = self.settings.get("model")
            if self.options.model and model != self.options.model:
                print(f"  [{self.role}] {self.options.model} missing from Codex catalog, using {model or 'Codex default'}")
        if model and model not in known:
            raise RuntimeError(f"Codex model {model!r} missing from models_cache.json")
        return {**({"model": model} if model else {}), **({"serviceTier": tier} if tier else {})}

    async def connect(self):
        self.workdir = tempfile.TemporaryDirectory(prefix="cohere-codex-")
        cwd = Path(self.workdir.name)
        command = self.settings.get("command") or "codex"
        web = f'web_search="{"live" if self.role in ("S1", "writer") else "disabled"}"'   # as on Claude: they search
        catalog = model_catalog(cwd, text_only=self.text_only)
        common = {"permissions": "cohere", "approvalPolicy": "never", **self.model_params(catalog)}
        argv = [shutil.which(command) or command, "app-server", *(x for c in (*CONFIG, web) for x in ("-c", c)),
                *(x for f in DISABLE for x in ("--disable", f)),
                "-c", f"model_catalog_json={json.dumps(str(catalog))}"]
        from .orchestrator import CODEX_PROXY                    # else it inherits the proxy (prepare_env)
        env = {**os.environ, **dict.fromkeys(PROXY_KEYS, CODEX_PROXY)} if CODEX_PROXY else None
        logs = self.root if self.text_only else self.logger.dir
        with open(logs / f"codex-{self.role}.log", "ab") as err:
            self.proc = await asyncio.create_subprocess_exec(*argv, cwd=cwd, env=env, stdin=asyncio.subprocess.PIPE,
                                                             stdout=asyncio.subprocess.PIPE, stderr=err, limit=64 << 20)
        self.reader = asyncio.create_task(self.listen())
        await self.call("initialize", {"clientInfo": {"name": "cohere-coevolve", "version": "1"},
                                       "capabilities": {"experimentalApi": True}})
        self.send({"method": "initialized"})
        common["cwd"] = str(cwd)
        if not self.text_only:
            await self.open_servers()
        self._common = common
        result = None
        if self.options.resume:
            try:
                result = await self.call("thread/resume", {"threadId": self.options.resume, "excludeTurns": True,
                                                           **common})
            except RPCError as error:                 # unknown session
                if error.code != -32600:
                    raise
                print(f"  [{self.role}] codex thread {self.options.resume} not resumed ({error}): starting a new one")
        resumed = result is not None
        if result is None:
            result = await self.call("thread/start", self.start_params())
        self.thread, self.model = result["thread"]["id"], result.get("model")
        for key in ("model", "serviceTier"):
            if key in common and result.get(key) != common[key]:
                raise RuntimeError(f"Codex selected {key} {result.get(key)!r}, expected {common[key]!r}")
        if self.text_only:
            return
        self.mark_transcript()
        if resumed and (cfg := context.settings(self.config)):
            await self.clear_context(cfg)

    def start_params(self):
        if self.text_only:
            return {"environments": [], "dynamicTools": [], "baseInstructions": TEXT_BASE,
                    "allowProviderModelFallback": False, **self._common}
        return {"environments": [], "dynamicTools": [COHERE], "baseInstructions": BASE, **self._common}

    async def clear_context(self, cfg, codex_home=None):
        """Idle, the thread's last model call read >= ``trigger_tokens`` and clearing it (context.py) saves >=
        ``min_saving_tokens``: a new thread gets the full injection, then the cleared history; logged.  -> (thread id,
        the clear's stats or None)."""
        if self.turn is not None or self.tasks or not self.thread:
            return self.thread, None
        path = find_transcript(self.thread, codex_home=codex_home)
        before = context.codex_tokens(path) if path else 0
        if before < cfg["trigger_tokens"]:
            return self.thread, None
        items, stats = context.clear_items(transcript_items(path), cfg)
        if stats["est_removed"] < cfg["min_saving_tokens"]:
            return self.thread, None
        started = await self.call("thread/start", self.start_params())
        self.thread, self.model = started["thread"]["id"], started.get("model") or self.model
        await self.inject()
        if items:
            await self.call("thread/inject_items", {"threadId": self.thread, "items": items})
        self.mark_transcript()                                   # the injected history's exec scripts are logged already
        stats = {"tokens_before": before, **stats}
        print(f"  [clear] {self.role} -> thread {self.thread[:8]}: {context.summary(stats)}")
        self.logger.message(self.role, {"context_cleared": stats})
        return self.thread, stats

    def mark_transcript(self):
        """Log exec scripts from the thread's transcript as from now: its current end (0: no file yet, a new thread)."""
        try:
            self.transcript = find_transcript(self.thread)
            self.offset = self.transcript.stat().st_size if self.transcript else 0
        except OSError:
            self.transcript, self.offset = None, 0

    def log_exec(self):
        """Log the model's new exec scripts (code mode: its JavaScript, which reaches us only as the nested cohere calls;
        the app-server emits no item for it, the transcript has it): the complete transcript lines after the offset.  Errors
        are swallowed: logging never breaks a phase."""
        with contextlib.suppress(Exception):
            self.transcript = self.transcript or find_transcript(self.thread)
            if not self.transcript:
                return
            with open(self.transcript, "rb") as f:
                f.seek(self.offset)
                for line in f:
                    if not line.endswith(b"\n"):              # still being written: read it next time
                        break
                    self.offset += len(line)
                    if b'"custom_tool_call"' not in line:     # cheap: most lines are messages / images / outputs
                        continue
                    try:
                        p = json.loads(line).get("payload") or {}
                    except ValueError:
                        continue
                    if p.get("type") == "custom_tool_call" and p.get("name") == "exec":
                        code = str(p.get("input", ""))
                        self.logger.message(self.role, {"exec": code})
                        print(f"  {self.role} -> exec {code.strip()[:160].replace(chr(10), '⏎')}")

    async def query(self, prompt):
        """A message into the session (str, or the content-block messages bus.report sends): a new turn, or -- a turn
        running -- into that turn; then init is emitted at once, in stream order.  "/compact" compacts the thread."""
        if prompt == "/compact":
            await self.call("thread/compact/start", {"threadId": self.thread})
            return
        items = []
        if isinstance(prompt, str):
            items.append({"type": "text", "text": prompt, "text_elements": []})
        else:
            async for message in prompt:
                content = message["message"]["content"]
                for block in [{"type": "text", "text": content}] if isinstance(content, str) else content:
                    if block.get("type") == "text":
                        items.append({"type": "text", "text": block["text"], "text_elements": []})
                    elif block.get("type") == "image":
                        source = block["source"]
                        items.append({"type": "image", "url": f"data:{source['media_type']};base64,{source['data']}"})
        if not self.injected and self.turn is None:       # not into a running turn (after a compaction in it)
            await self.inject()
        running = self.turn

        def steered(result):                                  # the active turn's id back: the input joined it
            if running and (result.get("turn") or {}).get("id") == running:
                self.emit(SystemMessage("init", {"session_id": self.thread, "turn_id": running, "steered": True}))
        await self.call("turn/start", {"threadId": self.thread, "input": items, "environments": [],
                                       **({"effort": self.options.effort} if self.options.effort else {})}, steered)

    async def receive_messages(self):
        while (msg := await self.messages.get()) is not None:
            yield msg

    async def receive_response(self):
        async for msg in self.receive_messages():
            yield msg
            if isinstance(msg, ResultMessage):
                return

    async def interrupt(self):
        """End the running turn ("interrupted", even with a tool call pending); its open calls are dropped (drop)."""
        for cid in list(self.open):
            self.drop(cid)
        if self.turn:
            await self.call("turn/interrupt", {"threadId": self.thread, "turnId": self.turn})

    async def disconnect(self):
        for cid in list(self.open):                           # their Bash killed, the others' ends awaited (an MCP
            self.drop(cid)                                    # server closed under a call fails or hangs it)
        _, late = await asyncio.wait(self.tasks, timeout=DRAIN_S) if self.tasks else ((), ())
        for task in late:                                     # logged ABANDONED (run)
            task.cancel()
        if late:
            await asyncio.wait(late, timeout=5)
        if self.holder:
            self.closing.set()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.holder, 10)
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 10)
            except asyncio.TimeoutError:
                self.proc.kill()
        if self.reader:
            self.reader.cancel()
        if self.workdir:
            self.workdir.cleanup()

    # -- JSON-RPC ------------------------------------------------------------------------------------------------
    def send(self, obj):
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())

    async def call(self, method, params, then=None):
        """A request; ``then(result)`` runs in the reader, before any later line of the stream is handled."""
        if self.reader.done():
            raise RPCError({"message": "codex app-server exited"})
        self.seq += 1
        future = asyncio.get_running_loop().create_future()
        self.pending[self.seq] = (future, then)
        self.send({"id": self.seq, "method": method, "params": params})
        return await future

    def drop(self, cid):
        """Call ``cid`` ends unanswered (Codex dropped it: the model ended its exec cell, or the turn ended).  Its Bash
        is cancelled if pending or terminated if running. Other calls run
        to its end (an in-process one cut half-way breaks its state; a robot action is queued anyway), logged with its
        real result and ``dropped``."""
        if cid in self.open:
            self.dropped.add(cid)
            if proc := self.procs.get(cid):
                kill(proc)

    def emit(self, msg):
        self.messages.put_nowait(msg)

    def spawn(self, coro):
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def listen(self):
        try:
            while line := await self.proc.stdout.readline():
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                if "method" not in m:                          # a response
                    future, then = self.pending.pop(m.get("id"), (None, None))
                    if future is None or future.done():
                        continue
                    if "error" in m:
                        future.set_exception(RPCError(m["error"]))
                        continue
                    if then:
                        then(m.get("result") or {})
                    future.set_result(m.get("result"))
                elif "id" in m:                                # a request: the model calls cohere
                    if m["method"] == "item/tool/call" and not self.text_only:
                        p = m.get("params") or {}         # open before the next line (its drop) is read
                        self.open[p.get("callId")] = self.spawn(self.tool_call(m["id"], p))
                    else:
                        self.send({"id": m["id"], "error": {"code": -32601, "message": f"{m['method']} unsupported"}})
                else:
                    self.notify(m["method"], m.get("params") or {})
        finally:
            for future, _ in self.pending.values():
                if not future.done():
                    future.set_exception(RPCError({"message": "codex app-server exited"}))
            self.messages.put_nowait(None)

    def notify(self, method, p):
        item = p.get("item") or {}
        if method == "turn/started":
            self.turn, self.answer, self.began, self.before = p["turn"]["id"], "", time.monotonic(), self.usage
            self.calls = 0
            self.emit(SystemMessage("init", {"session_id": self.thread, "turn_id": self.turn}))
        elif method == "item/completed" and item.get("type") == "agentMessage" and item.get("text"):
            if item.get("phase") != "commentary":
                self.answer = item["text"]
            self.emit(AssistantMessage([TextBlock(item["text"])], self.model))
        elif method == "item/completed" and item.get("type") == "contextCompaction":
            self.forget()                                     # the summary replaced our injection: in full again
            tokens = lambda usage: ((usage or {}).get("last") or {}).get("totalTokens")    # noqa: E731
            self.emit(SystemMessage("compact_boundary", {"compact_metadata": {   # post: Codex's estimate after it
                "trigger": "manual", "pre_tokens": tokens(self.before),
                "post_tokens": tokens(self.usage) if self.usage is not self.before else None}}))
        elif method == "item/completed" and item.get("type") == "dynamicToolCall" and item.get("status") == "failed":
            self.drop(item.get("id"))                         # the model ended its exec cell
        elif method == "thread/tokenUsage/updated":
            self.usage = p.get("tokenUsage")
        elif method == "turn/completed":
            if not self.text_only:
                self.log_exec()
            self.finish(p.get("turn") or {})

    def finish(self, turn):
        """turn/completed -> ResultMessage (tokens in usage; total_cost_usd None)."""
        status, error = turn.get("status"), turn.get("error") or {}
        info = error.get("codexErrorInfo")
        kind = info if isinstance(info, str) else next(iter(info), None) if isinstance(info, dict) else None
        detail = info.get(kind) if isinstance(info, dict) else None
        http = detail.get("httpStatusCode") if isinstance(detail, dict) else None
        subtype = {"completed": "success", "interrupted": "error_max_turns" if self.capped else
                   "error_during_execution"}.get(status, f"codex_{kind or status}")
        if status == "failed":
            print(f"  [{self.role}] codex turn failed: {kind} {f'(HTTP {http}) ' if http else ''}{error.get('message')}")
        self.turn, self.capped = None, False
        self.emit(ResultMessage(subtype=subtype, duration_ms=int((time.monotonic() - self.began) * 1000),
                                duration_api_ms=0, is_error=subtype != "success", num_turns=1, session_id=self.thread,
                                total_cost_usd=None, usage=self.usage, api_error_status=http,
                                result=error.get("message") if status == "failed" else self.answer))

    # -- the phase's tools ---------------------------------------------------------------------------------------
    async def open_servers(self):
        """The role's MCP servers as MCP clients (in-process SDK servers directly, stdio ones as subprocesses), held
        open by one task (their contexts end in the task that opened them); then the tool catalog."""
        from mcp import Client
        from mcp.client.stdio import StdioServerParameters
        ready, self.closing = asyncio.get_running_loop().create_future(), asyncio.Event()

        async def hold():
            try:
                async with contextlib.AsyncExitStack() as stack:
                    for name, cfg in (self.options.mcp_servers or {}).items():
                        server = cfg["instance"] if cfg.get("type") == "sdk" else StdioServerParameters(
                            command=cfg["command"], args=cfg.get("args", []),
                            env={**os.environ, **self.options.env, **cfg.get("env", {})})   # as the Claude CLI's
                        self.servers[name] = await stack.enter_async_context(Client(server))
                    ready.set_result(None)
                    await self.closing.wait()
            except Exception as error:                        # noqa: BLE001 -- connect() raises it
                if not ready.done():
                    ready.set_exception(error)
        self.holder = asyncio.create_task(hold())
        await ready
        self.catalog = {name: FILE_TOOLS[name] for name in self.options.tools or () if name in FILE_TOOLS}
        for name, note in self.gate.notes(self.role).items():          # e.g. B's Read while solving
            if name in self.catalog:
                self.catalog[name] = (f"{self.catalog[name][0]} {note}", self.catalog[name][1])
        # what Claude shows under "MCP Server Instructions": a server's own instructions (the tools server's error
        # codes and stop rule), injected with the system prompt
        self.server_notes = [f"## MCP server instructions: {server}\n{client.instructions}"
                             for server, client in self.servers.items() if client.instructions]
        for server, client in self.servers.items():
            for tool in (await client.list_tools()).tools:
                self.catalog[f"mcp__{server}__{tool.name}"] = (tool.description or "", tool.input_schema)

    def core(self, name):
        core = self.settings.get("core_tools") or CORE_TOOLS
        return name in core or name.rsplit("__", 1)[-1] in core

    async def inject(self):
        """The phase's system prompt (the file the Claude path uses) and tool catalog as a developer message: in full on
        a thread that has not had it (new, cleared, compacted), else only what changed since its last one (INJECTED;
        nothing when nothing did).  The catalog: core tools (config codex.core_tools) with description + schema, the
        others in one line each (``describe`` gives the rest); how to call them is the system prompt's (the orchestrator
        puts coevolve/manuals/codex.md in every Codex role's), so a change to it reaches a resumed thread as prompt
        lines."""
        prompt = self.options.system_prompt
        prompt = Path(prompt["path"]).read_text() if isinstance(prompt, dict) else prompt or ""
        if self.text_only:
            return await self.inject_prompt(prompt)
        prompt = "\n\n".join([prompt.rstrip(), *self.server_notes])
        tools = {name: entry(name, description, schema, self.core(name))
                 for name, (description, schema) in self.catalog.items()}
        store = self.root / INJECTED
        try:
            states = json.loads(store.read_text())
        except (OSError, ValueError):
            states = {}
        last = states.get(self.role) or {}
        if last.get("thread") != self.thread:
            listed = sorted(tools.values(), key=lambda line: not line.startswith("### "))
            body = (f"{prompt}\n\n## Tools\nUse absolute file paths; the working "
                    f"directory is {self.root}.\n\n" + "\n\n".join(listed))
        else:
            removed, added = changed_lines(last.get("prompt", ""), prompt)
            old = last.get("tools") or {}
            gone, new = [n for n in old if n not in tools], [line for n, line in tools.items() if old.get(n) != line]
            parts = (["Prompt lines removed:\n" + "\n".join(f"- {line}" for line in removed)] if removed else []) + (
                ["Prompt lines added:\n" + "\n".join(f"+ {line}" for line in added)] if added else []) + (
                [f"Tools removed (no longer callable): {', '.join(gone)}"] if gone else []) + (
                ["Tools added or changed:\n" + "\n\n".join(new)] if new else [])
            body = ("## Update: what changed in your instructions and tools since the "
                    "previous developer message; everything else stays as it was.\n\n" + "\n\n".join(parts)) \
                if parts else None
        await self.inject_prompt(body)
        states[self.role] = {"thread": self.thread, "prompt": prompt, "tools": tools}
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text(json.dumps(states, ensure_ascii=False))

    async def inject_prompt(self, body):
        if body:
            await self.call("thread/inject_items", {"threadId": self.thread, "items": [
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": body}]}]})
        self.injected = True

    def forget(self):
        """The thread lost its injection (a compaction): the next one is in full."""
        self.injected = False
        if self.text_only:
            return
        with contextlib.suppress(OSError, ValueError):
            store = self.root / INJECTED
            states = json.loads(store.read_text())
            if states.pop(self.role, None) is not None:
                store.write_text(json.dumps(states, ensure_ascii=False))

    def describe(self, names):
        """The ``describe`` pseudo-tool: full description + JSON schema of the named catalog tools."""
        names = [names] if isinstance(names, str) else names if isinstance(names, list) else []
        out = [entry(tool, *self.catalog[tool]) if (tool := self.resolve(str(n))) else f"### {n}\nnot in the catalog"
               for n in names]
        return (text("\n\n".join(out)), False) if out else (text('args: {"names": ["<tool>", ...]}'), True)

    def resolve(self, name):
        """A catalog name, or the one catalog tool named "...__<name>" (the prompts say phase_done, observe)."""
        if name in self.catalog:
            return name
        hits = [full for full in self.catalog if full.endswith(f"__{name}")]
        return hits[0] if len(hits) == 1 else None

    async def tool_call(self, rid, p):
        """One cohere call: run it, answer Codex, and show it as tool use / tool result messages."""
        self.log_exec()                                       # the script that makes this call, logged before it
        call = p.get("arguments") or {}
        name, args = str(call.get("name", "")), call.get("args")
        if isinstance(args, str):
            with contextlib.suppress(ValueError):
                args = json.loads(args)
        args = args if isinstance(args, dict) else {}
        tool, cid = self.resolve(name), p.get("callId")
        self.emit(AssistantMessage([ToolUseBlock(cid, tool or name, args)], self.model))
        try:
            content, error = self.describe(args.get("names")) if tool is None and name == DESCRIBE else \
                await self.run(tool, name, args, cid)
        finally:
            if self.open.get(cid) is asyncio.current_task():
                del self.open[cid]
            dropped = cid in self.dropped
            self.dropped.discard(cid)
        if dropped:                                           # nothing to answer, nothing the model saw
            return
        self.send({"id": rid, "result": {"success": not error, "contentItems": [
            {"type": "inputText", "text": c["text"]} if c["type"] == "text" else
            {"type": "inputImage", "imageUrl": f"data:{c['mimeType']};base64,{c['data']}"} for c in content]}})
        self.emit(UserMessage([ToolResultBlock(cid, content, error)]))
        if self.capped and self.turn:
            await self.call("turn/interrupt", {"threadId": self.thread, "turnId": self.turn})

    async def run(self, tool, name, args, cid):
        """Gate (as PreToolUse), run, log (as PostToolUse).  -> (content blocks, is_error)"""
        if tool is None:
            return text(f"no tool {name!r} in this phase: call a tool of the latest tool catalog (developer message) "
                        "by its name"), True
        self.calls += 1
        if self.options.max_turns and self.calls > self.options.max_turns:
            self.capped = True
            return text(f"max_turns: {self.options.max_turns} tool calls in this turn"), True
        data = {"hook_event_name": "PreToolUse", "session_id": self.thread, "cwd": str(self.root), "tool_name": tool,
                "tool_input": args, "tool_use_id": cid}
        decision = (await self.gate.hook(self.role)(data, cid, None))["hookSpecificOutput"]
        if decision["permissionDecision"] == "deny":                  # logged by the gate (Logger.denied)
            return text(f"PreToolUse:{tool} hook error: {decision['permissionDecisionReason']}"), True
        args = decision.get("updatedInput") or args                   # S1's Bash: the sandboxed command
        cancelled = False
        try:
            content, error = (text(CANCELLED + NOT_RUN), True) if cid in self.dropped else \
                await (self.mcp(tool, args) if tool.startswith("mcp__") else self.builtin(tool, args, cid))
        except asyncio.CancelledError:                                # disconnect, past DRAIN_S: logged so
            content, error, cancelled = text(ABANDONED), True, True
        except Exception as failure:                                  # noqa: BLE001 -- the model sees it
            content, error = text(f"{type(failure).__name__}: {failure}"), True
        outcome = {"error": "\n".join(c["text"] for c in content if c["type"] == "text")} if error else \
            {"tool_response": content}
        await self.logger.hook(self.role)({"hook_event_name": "PostToolUse", "session_id": self.thread,
                                           "tool_name": tool, "tool_input": args, "tool_use_id": cid, **outcome,
                                           **({"dropped": True} if cid in self.dropped else {})}, cid, None)
        if cancelled:
            raise asyncio.CancelledError
        return content, error

    async def mcp(self, tool, args):
        _, server, name = tool.split("__", 2)
        result = await self.servers[server].call_tool(name, args)
        return [{"type": "text", "text": c.text} if c.type == "text" else
                {"type": "image", "data": c.data, "mimeType": c.mime_type}
                for c in result.content if c.type in ("text", "image")], bool(result.is_error)

    async def builtin(self, tool, args, cid=None):
        return await self.bash(args, cid) if tool == "Bash" else \
            await asyncio.to_thread(getattr(self, tool.lower()), args)

    def path(self, value=None, write=False):
        """An absolute path (a relative one is in the root).  The gate (hooks.Gate, run before) decides what a role may
        read, as for Claude's Read / Glob / Grep -- repo files outside the root too; a write stays inside the root ('..'
        cannot leave it; a symlink in it may point out: tools/_common.py, refused by the gate)."""
        p = Path(os.path.normpath(self.root / (value or ".")))
        if write and not p.is_relative_to(self.root):
            raise ValueError(f"{p} is outside the working directory {self.root}")
        return p

    def read(self, a):
        p = self.path(a.get("file_path"))
        if p.suffix.lower() in IMAGES:
            return [{"type": "image", "data": base64.b64encode(p.read_bytes()).decode(),
                     "mimeType": IMAGES[p.suffix.lower()]}], False
        first = max(int(a.get("offset") or 1), 1)
        lines = p.read_text(errors="replace").splitlines()[first - 1:first - 1 + int(a.get("limit") or 2000)]
        return text("\n".join(f"{n:6}\t{line[:2000]}" for n, line in enumerate(lines, first)) or "(empty)"), False

    def write(self, a):
        p = self.path(a["file_path"], write=True)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(a.get("content", ""))
        return text(f"wrote {p}"), False

    def edit(self, a):
        p, old, new = self.path(a["file_path"], write=True), a.get("old_string", ""), a.get("new_string", "")
        body = p.read_text()
        n = body.count(old) if old else 0
        if n != 1 and not (n > 1 and a.get("replace_all")):
            return text(f"old_string {'not found' if not n else f'occurs {n} times (more context or replace_all)'}"
                        f" in {p}"), True
        p.write_text(body.replace(old, new) if a.get("replace_all") else body.replace(old, new, 1))
        return text(f"edited {p}"), False

    def glob(self, a):
        """Matching files, newest first: names only, so every role may list any (the gate allows Glob, as Claude's)."""
        base, pattern = self.path(a.get("path")), str(a.get("pattern") or "*")
        if os.path.isabs(pattern):
            base, pattern = Path(os.path.sep), os.path.relpath(pattern, os.path.sep)
        hits = [p for p in base.glob(pattern) if p.is_file() and not SKIP & set(p.parts)]
        hits.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return text("\n".join(map(str, hits[:100])) or "No files found"), False

    def grep(self, a):
        base, mode = self.path(a.get("path")), a.get("output_mode") or "files_with_matches"
        rx, glob, out = re.compile(a["pattern"], re.I if a.get("-i") else 0), a.get("glob"), []
        for p in [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file() and not p.is_symlink()
                                                      and not SKIP & set(p.relative_to(base).parts)):
            if glob and not (fnmatch.fnmatch(p.name, glob) or fnmatch.fnmatch(os.path.relpath(p, self.root), glob)):
                continue
            try:
                hits = [(n, line) for n, line in enumerate(p.read_text().splitlines(), 1) if rx.search(line)]
            except (UnicodeDecodeError, OSError):
                continue
            if hits:
                out += [f"{p}:{n}:{line[:500]}" for n, line in hits] if mode == "content" else \
                    [f"{p}:{len(hits)}" if mode == "count" else str(p)]
        return text("\n".join(out[:int(a.get("head_limit") or 250)]) or "No matches"), False

    async def bash(self, a, cid=None):
        limit = min(int(a.get("timeout") or 120000), 600000) / 1000
        proc = await asyncio.create_subprocess_exec("/bin/bash", "-c", str(a.get("command", "")), cwd=self.root,
                                                    env={**os.environ, **self.options.env},   # as the Claude CLI's
                                                    stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.STDOUT, start_new_session=True)
        self.procs[cid] = proc
        if cid in self.dropped:                                       # dropped while it was being started
            kill(proc)
        try:
            out = (await asyncio.wait_for(proc.communicate(), limit))[0].decode(errors="replace")
        except BaseException as stop:                                 # timeout, or cancelled (disconnect)
            kill(proc)
            if not isinstance(stop, asyncio.TimeoutError):
                raise
            return text(f"Command timed out after {limit:g} s"), True
        finally:
            self.procs.pop(cid, None)
        if cid in self.dropped and proc.returncode == -signal.SIGKILL:
            return text(CANCELLED + KILLED), True
        out, code = out if len(out) <= TRIM else out[:TRIM] + f"\n... [{len(out)} chars, cut]", proc.returncode
        return text((out + (f"\n[exit code {code}]" if code else "")).strip() or "(no output)"), bool(code)
