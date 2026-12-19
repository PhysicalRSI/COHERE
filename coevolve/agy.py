"""Antigravity CLI sessions for the writer and reviewer over ACP.

Each role has a persistent home per experiment. The CLI and its tools share
a bubblewrap sandbox, including the read-only login file and the proxy.
The proxy permits configured service endpoints for both roles and public
web access for the writer. The sandbox grants tool permissions automatically.
Only calls to the in-process ctl server go through Gate.hook.
"""
from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

from claude_agent_sdk import (AssistantMessage, ResultMessage, SystemMessage, TextBlock, ToolResultBlock,
                              ToolUseBlock, UserMessage)

from .codex import RPCError
from .egress import FORWARD, PORT, PYTHON, Egress, proxy_env
from .hooks import BWRAP, WRITER, jail, offline_view
from . import library

APP = ".gemini/antigravity-cli"                    # agy's app data under its HOME
TOKEN = "antigravity-oauth-token"                  # the account's login (never read here: bound in, read-only)
# The egress proxy's default: what a turn and "/compact" need (2026-12-10); refused without harm: play.googleapis.com
# (telemetry), www. and aicode.googleapis.com, lh3.googleusercontent.com (the avatar), the auto-updater.
EGRESS = ("oauth2.googleapis.com:443", "daily-cloudcode-pa.googleapis.com:443", "jetski-webchannel.googleapis.com:443")
QUOTA = re.compile(r"RESOURCE_EXHAUSTED|quota|\b429\b|exhausted your capacity|usage limit|rate.?limit", re.I)
ENV = ("PATH", "LANG", "LC_ALL", "USER", "LOGNAME", "TERM")    # all agy inherits of the orchestrator's environment
# stdio <-> unix socket: agy's MCP server process for an in-process server (serve_mcp is at the other end)
RELAY = """import os, socket, sys, threading
s = socket.socket(socket.AF_UNIX); s.connect(sys.argv[1])
def up():
    while d := os.read(0, 65536): s.sendall(d)
    s.shutdown(socket.SHUT_WR)
threading.Thread(target=up, daemon=True).start()
while d := s.recv(65536): os.write(1, d)
"""


def confine(argv, work, run_dir, home, token, readable=(), pythons=(), writable=()):
    """``argv`` inside bubblewrap: no namespace shared with the host (--unshare-all: network, pids, IPC, ...); the file
    system hooks.offline_view's (/ read-only, /tmp and /run private, /home emptied but for the repo, the interpreters
    of ``pythons`` and ``readable``, read-only, with robot state hidden) with the agy binary
    (argv[0]) and ``work`` (the working directory) shown, ``writable`` (in it), ``run_dir`` (the unix sockets) and
    ``home`` (HOME) writable, ``token`` read-only at agy's login path.  FORWARD gives the egress proxy
    (``<run_dir>/egress.sock``) at 127.0.0.1:PORT."""
    if not BWRAP:
        raise RuntimeError("agy runs only confined, and bwrap is not installed")
    view = offline_view([*writable, run_dir, home], [argv[0], work, *readable], pythons)
    return [*jail(view, "--ro-bind", str(token), str(Path(home) / APP / TOKEN), "--unshare-all", "--new-session",
                  "--chdir", str(work)),
            "--", PYTHON, "-I", "-c", FORWARD, str(PORT), str(Path(run_dir) / "egress.sock"), *argv]


def text_of(content):
    """The text of ACP content blocks (tool call content, prompt blocks)."""
    out = []
    for block in content or ():
        block = block.get("content", block) if isinstance(block, dict) else {}
        if block.get("type") == "text":
            out.append(block.get("text", ""))
    return "\n".join(out)


class AgyClient:
    """``agy acp``, confined, as one role's session, with what the orchestrator uses of ClaudeSDKClient."""

    def __init__(self, options, gate, logger, role, config):
        if other := [n for n, c in (options.mcp_servers or {}).items() if n != "ctl" or c.get("type") != "sdk"]:
            raise ValueError(f"agy takes the in-process ctl MCP server only, not {', '.join(other)}")
        self.options, self.gate, self.logger, self.role = options, gate, logger, role
        self.settings = (config or {}).get("agy") or {}
        self.root = Path(options.cwd).resolve()
        self.model = options.model or self.settings.get("model")
        self.log, self.log_start = logger.dir / f"agy-{role}.log", 0
        self.messages, self.pending, self.seq, self.tasks = asyncio.Queue(), {}, itertools.count(1), set()
        self.thread = None                             # the agy session id (Orchestrator.compact reads it, as Codex's)
        self.proc = self.reader = self.holder = self.closing = self.run_dir = None
        self.servers, self.listeners, self.calls = {}, [], {}
        self.running, self.chunks, self.answer, self.began = False, [], "", time.monotonic()
        self.used = self.size = None                   # context tokens (usage_update)
        self.tool_calls, self.capped, self.compacting = 0, False, False

    # -- the ClaudeSDKClient interface ---------------------------------------------------------------------------
    async def connect(self):
        self.run_dir = Path(tempfile.mkdtemp(prefix=f"cohere-agy-{self.role}-"))
        home = library.AGY_ROOT / library.exp_name(self.logger.dir.parents[1]) / self.role
        (home / APP).mkdir(parents=True, exist_ok=True)
        library.AGY_ROOT.chmod(0o700)                                               # private
        token = Path(self.settings.get("token") or Path.home() / APP / TOKEN).expanduser()
        egress = Egress(self.settings.get("egress", EGRESS),
                        lambda line: self.logger.message(self.role, {"egress_refused": line}), web=self.role == WRITER)
        self.listeners.append(await asyncio.start_unix_server(egress.handle, self.run_dir / "egress.sock"))
        await self.open_servers()
        command = self.settings.get("command") or "agy"
        argv = confine([shutil.which(command) or command, "acp"], self.root, self.run_dir, home, token,
                       [p for p in (self.gate.root, self.gate.records) if p],
                       [self.gate.python], [self.root / n for n in ("tools", library.SKILLS, library.PACKAGES)
                                            if (self.root / n).is_dir()] if self.role == WRITER else ())
        (self.run_dir / "runtime").mkdir()
        env = {**{k: os.environ[k] for k in ENV if k in os.environ}, "HOME": str(home), **proxy_env(),
               "COHERE_RUNTIME_DIR": str(self.run_dir / "runtime"), **self.gate.python_env(self.role)}
        with open(self.log, "ab") as err:
            self.log_start = err.tell()
            self.proc = await asyncio.create_subprocess_exec(*argv, env=env, stdin=asyncio.subprocess.PIPE,
                                                             stdout=asyncio.subprocess.PIPE, stderr=err, limit=64 << 20)
        self.reader = asyncio.create_task(self.listen())
        await self.call("initialize", {"protocolVersion": 1, "clientInfo": {"name": "cohere-coevolve", "version": "1"},
                                       "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False},
                                                              "terminal": False}})
        # The system prompt and MCP servers go with session/resume, which holds them for this process only: given to
        # session/new as well, that prompt would stay in the session for good, beside every later one.
        servers = [{"name": name, "command": PYTHON, "args": ["-I", "-c", RELAY, str(self.run_dir / f"{name}.sock")],
                    "env": []} for name in self.servers]
        params = {"cwd": str(self.root), "mcpServers": servers, "_meta": {"antigravity": {
            "systemPrompt": {"append": self.system_prompt()}}}}
        if self.options.resume:
            try:
                await self.call("session/resume", {"sessionId": self.options.resume, **params})
                self.thread = self.options.resume
            except RPCError as error:                 # agy: -32603 "Failed to read session <id>; ..."
                print(f"  [{self.role}] agy session {self.options.resume} not resumed ({error}): starting a new one")
        if self.thread is None:
            self.thread = (await self.call("session/new", {"cwd": str(self.root), "mcpServers": []}))["sessionId"]
            await self.call("session/resume", {"sessionId": self.thread, **params})
        if self.model:
            await self.call("session/set_model", {"sessionId": self.thread, "modelId": self.model})

    def system_prompt(self):
        prompt = self.options.system_prompt
        return Path(prompt["path"]).read_text() if isinstance(prompt, dict) else prompt or ""

    async def query(self, prompt):
        """``prompt`` (a str: the writer's and reviewer's are) as one turn; "/compact" compacts the session."""
        self.began, self.answer, self.tool_calls, self.capped, self.calls = time.monotonic(), "", 0, False, {}
        self.compacting, self.running = prompt == "/compact", True
        self.emit(SystemMessage("init", {"session_id": self.thread}))
        self.spawn(self.turn(prompt))

    async def turn(self, prompt):
        """One session/prompt: its reply ends the turn -> ResultMessage."""
        try:
            result, error = await self.call("session/prompt", {"sessionId": self.thread, "prompt": [
                {"type": "text", "text": prompt}]}), None
        except RPCError as failure:
            result, error = {}, str(failure)
        self.running = False
        self.flush()
        reason, usage = result.get("stopReason"), result.get("usage") or {}
        if self.compacting and reason == "end_turn":       # the summary is a checkpoint step: no event of its own;
            read = sum(usage.get(k) or 0 for k in ("inputTokens", "cachedReadTokens", "cachedWriteTokens"))
            self.emit(SystemMessage("compact_boundary", {"compact_metadata": {   # the summariser read the context:
                "trigger": "manual", "pre_tokens": read or None, "post_tokens": None}}))   # its size after: unreported
        subtype = "success" if error is None and reason == "end_turn" else "agy_error" if error else \
            ("error_max_turns" if self.capped else "error_during_execution") if reason == "cancelled" else \
            f"agy_{reason}"
        quota = bool(error and QUOTA.search(error))
        if error:
            print(f"  [{self.role}] agy turn failed: {error[:300]}")
        self.emit(ResultMessage(subtype=subtype, duration_ms=int((time.monotonic() - self.began) * 1000),
                                duration_api_ms=0, is_error=subtype != "success", num_turns=1,
                                session_id=self.thread, total_cost_usd=None,
                                usage={**usage, "context_used": self.used, "context_size": self.size},
                                api_error_status=429 if quota else None, result=error or self.answer))

    async def receive_messages(self):
        while (msg := await self.messages.get()) is not None:
            yield msg

    async def receive_response(self):
        async for msg in self.receive_messages():
            yield msg
            if isinstance(msg, ResultMessage):
                return

    async def interrupt(self):
        """End the running turn (its prompt replies "cancelled")."""
        if self.running:
            self.send({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": self.thread}})

    async def disconnect(self):
        """agy saves the session as its stdin closes; then the sandbox, the servers and the run dir go."""
        if self.proc and self.proc.returncode is None:
            with contextlib.suppress(Exception):
                self.proc.stdin.close()
                await asyncio.wait_for(self.proc.wait(), 10)
            if self.proc.returncode is None:
                self.proc.terminate()
                try:
                    await asyncio.wait_for(self.proc.wait(), 5)
                except asyncio.TimeoutError:
                    self.proc.kill()
        for task in [*self.tasks, *([self.reader] if self.reader else [])]:
            task.cancel()
        for listener in self.listeners:
            listener.close()
        if self.holder:
            self.closing.set()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.holder, 10)
        if self.run_dir:
            shutil.rmtree(self.run_dir, ignore_errors=True)

    # -- JSON-RPC ------------------------------------------------------------------------------------------------
    def send(self, obj):
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())

    async def call(self, method, params):
        if self.reader.done():
            raise self.exited()
        rid = next(self.seq)
        future = self.pending[rid] = asyncio.get_running_loop().create_future()
        self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        return await future

    def emit(self, msg):
        self.messages.put_nowait(msg)

    def spawn(self, coro):
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def listen(self):
        try:
            while line := await self.proc.stdout.readline():
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                if "method" not in m:                          # a reply
                    future = self.pending.pop(m.get("id"), None)
                    if future and not future.done():
                        if "error" in m:
                            future.set_exception(RPCError(m["error"]))
                        else:
                            future.set_result(m.get("result") or {})
                elif "id" in m:                                # agy asks
                    self.answer_request(m)
                elif m["method"] == "session/update":
                    await self.update((m.get("params") or {}).get("update") or {})
        finally:
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(self.exited())
            self.messages.put_nowait(None)

    def exited(self):
        """agy is gone: the error, with what it (or bwrap) wrote last."""
        try:
            tail = self.log.read_bytes()[self.log_start:].decode(errors="replace").strip()[-2000:]
        except OSError:
            tail = ""
        return RPCError({"message": "agy acp exited" + (f": {tail}" if tail else "")})

    def answer_request(self, m):
        """A permission: granted (the confinement is the limit); nothing else is offered (fs / terminal: not in our
        capabilities)."""
        if m["method"] != "session/request_permission":
            self.send({"jsonrpc": "2.0", "id": m["id"], "error": {"code": -32601, "message": f"{m['method']} "
                                                                  "unsupported"}})
            return
        options = (m.get("params") or {}).get("options") or ()
        option = next((o for o in options if str(o.get("kind", "")).startswith("allow")), None)
        self.send({"jsonrpc": "2.0", "id": m["id"], "result": {"outcome": {"outcome": "selected", "optionId":
                                                                           option["optionId"]} if option else
                                                                {"outcome": "cancelled"}}})

    async def update(self, u):
        kind = u.get("sessionUpdate")
        if kind == "agent_message_chunk":
            self.chunks.append(text_of([u.get("content")]))
        elif kind == "usage_update":
            self.used, self.size = u.get("used"), u.get("size")
        elif kind == "tool_call" and u.get("toolCallId") not in self.calls:
            self.flush()
            cid, name, args = u["toolCallId"], self.tool_name(u), u.get("rawInput") or {}
            self.calls[cid] = (name, args)
            self.emit(AssistantMessage([ToolUseBlock(cid, name, args)], self.model))
            self.tool_calls += 1
            if self.options.max_turns and self.tool_calls > self.options.max_turns and not self.capped:
                self.capped = True
                await self.interrupt()
        elif kind == "tool_call_update" and u.get("status") in ("completed", "failed"):
            cid = u.get("toolCallId")
            name, args = self.calls.pop(cid, (self.tool_name(u), u.get("rawInput") or {}))
            output = text_of(u.get("content")) or json.dumps(u.get("rawOutput") or {}, ensure_ascii=False)
            error = u["status"] == "failed"
            self.emit(UserMessage([ToolResultBlock(cid, output, error)]))
            await self.logger.hook(self.role)({"hook_event_name": "PostToolUse", "session_id": self.thread,
                                               "tool_name": name, "tool_input": args, "tool_use_id": cid,
                                               **({"error": output} if error else {"tool_response": output})},
                                              cid, None)

    def tool_name(self, u):
        """agy's name of a tool call; an MCP tool's "mcp_<server>_<tool>" as Claude's "mcp__<server>__<tool>"."""
        name = u.get("name") or u.get("title") or "?"
        server = next((s for s in self.options.mcp_servers or {} if name.startswith(f"mcp_{s}_")), None)
        return f"mcp__{server}__{name[len(server) + 5:]}" if server else name

    def flush(self):
        """The agent message streamed so far -> one AssistantMessage (the latest is the turn's answer)."""
        if text := "".join(self.chunks).strip():
            self.answer = text
            self.emit(AssistantMessage([TextBlock(text)], self.model))
        self.chunks = []

    # -- the role's MCP servers ----------------------------------------------------------------------------------
    async def open_servers(self):
        """The role's in-process MCP server as an MCP client, held open by one task (its context ends in the task
        that opened it), served on <run>/<name>.sock (serve_mcp)."""
        from mcp import Client
        ready, self.closing = asyncio.get_running_loop().create_future(), asyncio.Event()

        async def hold():
            try:
                async with contextlib.AsyncExitStack() as stack:
                    for name, cfg in (self.options.mcp_servers or {}).items():
                        self.servers[name] = await stack.enter_async_context(Client(cfg["instance"]))
                    ready.set_result(None)
                    await self.closing.wait()
            except Exception as error:                        # noqa: BLE001 -- connect() raises it
                if not ready.done():
                    ready.set_exception(error)
        self.holder = asyncio.create_task(hold())
        await ready
        for name, client in self.servers.items():
            self.listeners.append(await asyncio.start_unix_server(
                lambda r, w, n=name, c=client: self.serve_mcp(n, c, r, w), self.run_dir / f"{name}.sock"))

    async def serve_mcp(self, name, client, reader, writer):
        """MCP over newline-delimited JSON-RPC for ``client``'s server: initialize, ping, tools/list (every tool
        always loaded: agy would otherwise list it only on demand), tools/call (gated)."""
        async def answer(m):
            method, p = m["method"], m.get("params") or {}
            reply = {"jsonrpc": "2.0", "id": m["id"]}
            try:
                if method == "initialize":
                    reply["result"] = {"protocolVersion": p.get("protocolVersion"), "capabilities": {"tools": {}},
                                       "serverInfo": {"name": name, "version": "1"},
                                       **({"instructions": client.instructions} if client.instructions else {})}
                elif method == "ping":
                    reply["result"] = {}
                elif method == "tools/list":
                    reply["result"] = {"tools": [{**t.model_dump(by_alias=True, exclude_none=True, mode="json"),
                                                  "_meta": {"antigravity/alwaysLoad": True}}
                                                 for t in (await client.list_tools()).tools]}
                elif method == "tools/call":
                    reply["result"] = await self.mcp_call(name, client, p)
                else:
                    reply["error"] = {"code": -32601, "message": f"{method} unsupported"}
            except Exception as failure:                      # noqa: BLE001 -- agy shows it to the model
                reply["error"] = {"code": -32603, "message": f"{type(failure).__name__}: {failure}"}
            writer.write((json.dumps(reply) + "\n").encode())
        try:
            while line := await reader.readline():
                with contextlib.suppress(ValueError):
                    m = json.loads(line)
                    if "id" in m and "method" in m:
                        self.spawn(answer(m))
        finally:
            writer.close()

    async def mcp_call(self, server, client, p):
        """One tools/call: the gate (as PreToolUse; deny -> an error result), then the in-process server."""
        tool, args, cid = f"mcp__{server}__{p.get('name')}", p.get("arguments") or {}, f"mcp-{next(self.seq)}"
        data = {"hook_event_name": "PreToolUse", "session_id": self.thread, "cwd": str(self.root), "tool_name": tool,
                "tool_input": args, "tool_use_id": cid}
        decision = (await self.gate.hook(self.role)(data, cid, None))["hookSpecificOutput"]
        if decision["permissionDecision"] == "deny":                  # logged by the gate (Logger.denied)
            return {"content": [{"type": "text", "text": f"PreToolUse:{tool} hook error: "
                                                         f"{decision['permissionDecisionReason']}"}], "isError": True}
        result = await client.call_tool(p.get("name"), decision.get("updatedInput") or args)
        return result.model_dump(by_alias=True, exclude_none=True, mode="json")
