"""Catalog recommendations for S1. Before an S2's goal reaches S1, and
on a failure while a goal is open -- a queued action's FAILED report (it waits for the line) or an S1 robot tool's
result with an error_code (``failure``: the result never waits, the line follows as a message of its own) --, one
small model call (config ``recommender``: model / codex_model, effort, timeout_s) names at most ``MAX_ITEMS`` of S1's skill cards
or evolved tools that may help, names only; S1 gets them as one neutral line (``line``).  A goal that needs nothing
-- it only resets / parks / retracts the arms or reports / observes (``no_need``) -- gets no call (a record of the
skip).

A call sends the goal (on a failure: also "<tool> <error_code>: <error sentence>") on one session for the whole run
(``Recommender``), whose system prompt is the catalog, built anew each episode: every skill card's name and ``when``
but ``common`` (always in S1's system prompt), every evolved tool's name and its description's whole first sentence
(``evolved_tools``: not the tools S1 always has, emergency_stop, reset, finish_session and lookup among them).  An
empty catalog (the seed's library): no call.  A message waits for the call at most ``timeout_s``, then goes without
a line.  Every recommendation is logged (messages.jsonl ``recommend``, its ``trigger``: goal, failure -- a queued
action's report -- or tool; ``dropped``: its line never reached S1, its goal closed or changed); ``summary`` counts
how many of the named cards / tools S1 used before its next goal (history, ``stats``, the writer's trace), the
dropped ones left out."""
from __future__ import annotations

import asyncio
from collections import Counter
import contextlib
import json
from pathlib import Path
import re
from string import Template
import subprocess
import time

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, ResultMessage
from tool_server import lookup

from .hooks import CARDS, S1, STOP_CODES, TOOLS_MCP, compact_session, server_tools
from . import library
from .bus import cost_delta, session_cost, sum_cost
from .library import REPO
from .profile import read_jsonl
from .prompts import read_prompt

MAX_ITEMS = 5
ROLE = "recommender"                  # its session's entry in logs/sessions.json, its /compact's in phases.json
CWD = Path("/tmp/cohere-recommend")      # Claude sessions' cwd (their transcripts' place): neutral, no project, no git
HARD_CAP_S = 30                       # a whole call (connect, answer) past this: the CLI is dropped
FAILS = 3                             # calls failed in a row on a resumed session (a history it cannot take): a new one
# Example prompt
WARM = ('A new episode starts; the catalog in your instructions is the current one. Reply with {"items": []}.')
#                                       ^ each episode's first call: the session resumed on the new prompt, warm
PROMPT = Path(__file__).parent / "prompts/coevolve/recommender.md"


def evolved_tools(root, python):
    """The evolved tools of ``root``'s tools/, as the tool server lists them -> {name: its description's whole first
    sentence}: not the server's own (FIXED: emergency_stop, finish_session, lookup, ...) nor the seed's (a module of
    the repo's tools/: move_to_pose, reset, ...), which S1 always has. A subprocess via hooks.server_tools: this
    process's ``tools`` package is the repo's."""
    listed = server_tools(root, python, "{n: lookup._first_sentence(d, None) for n, (d, _, _) in "
                                        "mcp_server._visible().items() if n not in mcp_server.FIXED}")
    seed = REPO / "tools"
    seed = {p.stem for p in seed.glob("*.py")} | {p.parent.name for p in seed.glob("*/__init__.py")}
    return {n: d for n, d in listed.items() if n not in seed}


def system_prompt(catalog):
    """PROMPT filled in ($max_items, $cards, $tools), read anew each episode as the other prompts."""
    listed = lambda entries: "\n".join(f"- {k}: {v}" for k, v in sorted(entries.items())) or "(none)"   # noqa: E731
    return Template(read_prompt(PROMPT)).safe_substitute(max_items=MAX_ITEMS, cards=listed(catalog["card"]),
                                                         tools=listed(catalog["tool"])).strip()


def parse(text, catalog):
    """The model's answer -> [(kind, name)]: at most MAX_ITEMS, names in the catalog only (an invented one is dropped;
    a known name under the wrong kind is put right), no repeats."""
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        items = json.loads(match[0]).get("items") if match else None
    except (ValueError, AttributeError):
        items = None
    out = []
    for item in items if isinstance(items, list) else ():
        if not isinstance(item, dict) or len(out) == MAX_ITEMS:
            continue
        name, kind = str(item.get("name", "")).strip().strip("`"), item.get("kind")
        kinds = [k for k in ("card", "tool") if name in catalog[k]]
        kind = kind if kind in kinds else kinds[0] if kinds else None
        if kind is not None and (kind, name) not in out:
            out.append((kind, name))
    return out


# Simple status and device-only goals can skip the catalog query.
ROUTINE = frozenset(
    "reset return go back move bring park retract stow withdraw raise lift open opened fully report confirm check "
    "verify tell me observe look describe see what you wait stay still stop done finished complete task when once "
    "after then now first next please just only briefly short one line sentence a an the both each all left right "
    "arm arms gripper grippers hand hands robot joint joints pose poses position positions home zero tcp opening "
    "openings state status measured current their your to at in on into up of and or with is are be if not already there "
    "that scene ready about max deviation error within cm mm m rad deg degrees s".split())
REPORT_OR_HOME = frozenset("reset home zero park retract stow withdraw report tell confirm check verify observe look".split())


def no_need(goal):
    """Query the model whenever any term falls outside the routine vocabulary."""
    terms = set(re.findall(r"[^\W\d_]+", goal.casefold()))
    return bool(REPORT_OR_HOME & terms) and terms <= ROUTINE


def line(items):
    """What S1 sees after the message, or "" for no items."""
    if not items:
        return ""
    read = f" — Read skills/{CARDS}/<name>.md" if any(kind == "card" for kind, _ in items) else ""
    return f"[may help: {', '.join(f'{kind} `{name}`' for kind, name in items)}{read}]"


def failure(tool, text):
    """An S1 robot tool's result that failed as a whole -> "<tool> <error_code>: <its error sentence>": its own
    error_code, or every one of its ``results`` failed (``reachable``: the first's; some pass: an answer, None).
    None too: no error_code, or a stop (STOP_CODES, CANCELLED)."""
    try:
        data = json.JSONDecoder().raw_decode(text, text.index("{"))[0]
    except ValueError:
        return None
    parts = data.get("results") if isinstance(data, dict) else None
    if isinstance(parts, list) and parts and not data.get("error_code") and all(
            isinstance(x, dict) and x.get("error_code") for x in parts):
        data = parts[0]
    code = data.get("error_code") if isinstance(data, dict) else None
    if not code or code in (*STOP_CODES, "CANCELLED"):
        return None
    return f"{tool} {code}: {str(data.get('error') or data.get('why') or '').split(chr(10))[0]}"


class Recommender:
    """One text-only CLI session for the whole run (Claude by default, Codex when given ``codex`` settings).
    Its system prompt is a file in the episode's log, out of S1's sight. ``sid`` is kept with the run's sessions
    (``keep``: logs/sessions.json "recommender" or "recommender@codex"), resumed
    across episodes and restarts with each episode's prompt (``prepare``), compacted with the others (``due``: set by
    orchestrator.maybe_compact).  A call holds the session (``acquire``: one at a time, in the order they came, a
    goal's or a failed action's ahead of the failed tool calls' waiting) for the whole of it in the background
    (``call``): its caller waits at most timeout_s, counting a call in flight before it (a tool call's: from when it
    is sent; no message waits for it); a later answer is dropped, the session stays.  A call that fails (an error,
    HARD_CAP_S): its CLI is dropped, the next call resumes the session; a resume that fails, a transcript gone or
    ``FAILS`` calls failed in a row: a new session.  ``on_result``:
    every ResultMessage (the account hold check); ``held``: the run is held (no call); ``spent``: the calls' cost
    since the last ``take``."""

    def __init__(self, cfg, on_result=None, sid=None, cost=0.0, keep=None, held=None, *, codex=None):
        if not PROMPT.is_file():
            raise SystemExit(f"{PROMPT} is missing (config recommender; null: no recommender)")
        self.cfg, self.on_result, self.keep = cfg, on_result or (lambda msg: None), keep or (lambda sid, cost: None)
        self.codex = codex
        self.held = held or (lambda: False)
        self.sid, self.cost, self.spent, self.due = sid, cost, 0.0, False   # the session and its cost so far
        self.catalog = self.prompt = self.client = self.running = None    # running: the call in flight (a task)
        self.lock, self.queued, self.urgent, self.fails = asyncio.Lock(), asyncio.Lock(), 0, 0

    async def prepare(self, root, python, logs):
        """The episode's catalog (its library stays as it is through the episode) into a new system prompt (in
        ``logs``), the session resumed on it: ``/compact``ed first when ``due`` (due still when that fails), then a
        first call (``WARM``) for the episode's first goal -- none when the account is held.  An empty catalog: no
        call this episode.  -> the compaction's (info, error, cost, duration_s), or None when none ran."""
        try:
            tools = await asyncio.to_thread(evolved_tools, root, python)
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as error:
            print(f"  [recommend] no tool list ({type(error).__name__}: {error}): skill cards only this episode")
            tools = {}
        cards = {c["name"]: c["when"] for c in lookup.cards(root)}
        self.catalog = {"card": cards, "tool": tools} if cards or tools else None
        text = self.catalog and system_prompt(self.catalog)
        await self.acquire()                          # a call in flight ends first (HARD_CAP_S at most)
        await self.discard()
        if self.catalog is None:
            self.lock.release()
            return None
        self.prompt = Path(logs) / "recommender-system.md"
        self.prompt.write_text(text)
        done = await self.compact() if self.due and self.sid else None
        if self.held():                               # its /compact's result: the account's hold (no more calls)
            self.lock.release()
        else:
            self.running = asyncio.create_task(self.call(WARM))
        return done

    async def compact(self):
        """``/compact`` the session (the lock held) -> (its compact_metadata or None, error or None, cost, duration_s),
        or None: nothing to compact (its transcript gone: a new session)."""
        started, info, error, base = time.monotonic(), None, None, None
        try:
            async with asyncio.timeout(HARD_CAP_S * 4):
                await self.connect()
                if self.sid is None:
                    self.due = False
                    return None
                base = self.cost
                info, error = await compact_session(self.client, self.result)
        except Exception as failed:                    # noqa: BLE001 -- the session simply stays long
            error = f"{type(failed).__name__}: {failed}"[:300]
            await self.discard()
        self.due = bool(self.sid and (error or not info))
        return info, error, cost_delta(self.cost, base), round(time.monotonic() - started, 1)

    async def __call__(self, goal, failure=None, trigger=None, live=None):
        """-> (the line for S1 or "", the log record or None: no catalog, no call).  ``failure``: the failed action or
        tool call and its error, after a goal ``goal``; ``trigger``: the record's (default: goal / failure).  A goal
        that needs nothing (``no_need``): no call, a record of the skip.  Any failure of the call: no line, the
        message goes on.  ``live()``: a tool call's goal still open once the session is its (else no call, a record
        of the skip)."""
        if self.catalog is None:
            return "", None
        if failure is None and no_need(goal):
            return "", {"trigger": "goal", "skipped": "no-need"}
        text = goal if failure is None else f"Goal: {goal}\nFailed action: {failure}"
        urgent, started, items, error = trigger != "tool", time.monotonic(), [], None
        try:
            if not urgent:                             # a tool call's time: from when it is sent
                await self.acquire(urgent)
                if live and not live():                # its goal closed or changed meanwhile
                    self.lock.release()
                    return "", {"trigger": trigger, "skipped": "goal-closed"}
                started = time.monotonic()
            async with asyncio.timeout(self.cfg.get("timeout_s", 3)):
                if urgent:
                    await self.acquire()               # a call in flight: after it, within this one's time
                answer = asyncio.get_running_loop().create_future()
                self.running = asyncio.create_task(self.call(text, answer))
                got = await answer
            if isinstance(got, Exception):
                raise got
            items = parse(got, self.catalog)
        except TimeoutError:
            error = "timeout"
        except Exception as failed:                    # noqa: BLE001
            error = f"{type(failed).__name__}: {failed}"[:300]
        return line(items), {"trigger": trigger or ("goal" if failure is None else "failure"),
                             "items": [list(item) for item in items],
                             "latency_s": round(time.monotonic() - started, 2), "timeout": error == "timeout",
                             **({"error": error} if error and error != "timeout" else {})}

    async def acquire(self, urgent=True):
        """The session for a call (or ``prepare``), in the order they came; ``urgent`` (all but the failed tool
        calls') ahead of the tool calls waiting, so a burst of these never holds a goal back."""
        if urgent:
            self.urgent += 1
            try:
                return await self.lock.acquire()
            finally:
                self.urgent -= 1
        async with self.queued:                       # the tool calls one after another
            while True:
                await self.lock.acquire()
                if not self.urgent:
                    return
                self.lock.release()                   # an urgent one waits: it goes first
                await asyncio.sleep(0)

    async def call(self, text, answer=None):
        """One whole call, the lock held (released at its end): ``text`` on the session (the CLI connected first if
        none), the answer into ``answer`` while its caller waits (an error too).  A failure (HARD_CAP_S among them):
        the CLI dropped, the session resumed next time (``FAILS`` in a row: a new one)."""
        try:
            async with asyncio.timeout(HARD_CAP_S):
                await self.connect()
                got = await self.exchange(text)
            if answer and not answer.done():
                answer.set_result(got)
            self.fails = 0
        except Exception as error:                     # noqa: BLE001
            if answer and not answer.done():
                answer.set_result(error)
            await self.discard()
            self.fails += 1
            if self.sid and self.fails >= FAILS:
                print(f"  [recommend] session {self.sid}: {self.fails} calls failed in a row, a new one next")
                self.sid = None
        finally:
            self.lock.release()

    async def connect(self):
        """The CLI on the session (``sid`` resumed; none, or its transcript gone: a new one), unless connected.  The
        resume itself fails: a new session next time."""
        if self.client is not None:
            return
        if self.codex is None:
            CWD.mkdir(exist_ok=True)
            if self.sid and not (library.transcripts(CWD) / f"{self.sid}.jsonl").exists():
                print(f"  [recommend] session {self.sid} has no transcript any more: starting a new one")
                self.sid = None
        if self.sid is None:
            self.cost, self.fails = 0.0, 0
        prompt = {"type": "file", "path": str(self.prompt)}
        if self.codex is not None:
            from .codex import CodexClient
            options = ClaudeAgentOptions(model=self.cfg.get("codex_model") or self.codex.get("model"),
                                         effort=self.cfg.get("effort"), resume=self.sid,
                                         system_prompt=prompt, cwd=str(self.prompt.parent))
            self.client = CodexClient(options, None, None, ROLE, {"codex": self.codex})
        else:
            self.client = ClaudeSDKClient(ClaudeAgentOptions(    # snapshot off: a resume sends the current prompt
                model=self.cfg.get("model"), effort=self.cfg.get("effort"), resume=self.sid, system_prompt=prompt,
                tools=[], allowed_tools=[], setting_sources=[], strict_mcp_config=True, mcp_servers={}, max_turns=1,
                permission_mode="dontAsk", cwd=str(CWD), extra_args={"system-prompt-snapshot": "off"}))
        try:
            await self.client.connect()
            if self.codex is not None and self.sid and self.client.thread != self.sid:
                self.sid = None                       # the thread was gone: nothing to compact before the warm-up
                self.cost, self.fails = 0.0, 0
        except BaseException as error:
            await self.discard()
            if self.sid and isinstance(error, Exception):
                print(f"  [recommend] resuming session {self.sid} failed ({type(error).__name__}): a new one next")
                self.sid = None
            raise

    async def exchange(self, text):
        await self.client.query(text)
        async for msg in self.client.receive_response():
            if isinstance(msg, ResultMessage):
                self.spent = sum_cost(self.spent, self.result(msg))
                if msg.is_error:
                    raise RuntimeError(f"{msg.subtype}: {str(msg.result)[:200]}")
                return msg.result or ""
        raise RuntimeError("the session ended")

    def result(self, msg):
        """A ResultMessage: the hold check; the session (a new one's id) and its cost (the CLI's total: the session's,
        a resumed one's too) kept with the run's.  -> its cost."""
        self.on_result(msg)
        cost, self.sid = self.cost, msg.session_id or self.sid
        self.cost = session_cost(cost, msg.total_cost_usd)
        self.keep(self.sid, self.cost)
        return cost_delta(self.cost, cost)

    def take(self):
        """The calls' cost since the last take (the orchestrator's, each episode; a /compact is a record of its own)."""
        spent, self.spent = self.spent, 0.0
        return spent

    async def discard(self):
        client, self.client = self.client, None
        if client:
            with contextlib.suppress(Exception):
                await client.disconnect()

    async def close(self):
        """The run ends: the call in flight cut, no CLI left behind (the session stays for the next run)."""
        if self.running and not self.running.done():
            self.running.cancel()
            await asyncio.wait([self.running])
        await self.discard()


# -- the hit rate ------------------------------------------------------------------------------------------------
def used(kind, name, call):
    """Did S1's call (calls.jsonl) use card / evolved tool ``name``?  A card: a call naming its file (Read, Bash,
    Grep).  A tool: a call of it, or one naming it (a queued action or hook, Python in Bash, its source read)."""
    blob = json.dumps(call.get("input") or {}, ensure_ascii=False)
    if kind == "card":
        return f"{CARDS}/{name}.md" in blob
    return call.get("tool") == TOOLS_MCP + name or re.search(rf"\b{re.escape(name)}\b", blob) is not None


COUNTS = ("n", "skipped", "timeouts", "errors", "items", "used")


def summary(d):
    """The recommendations in episode dir ``d`` (S1's messages.jsonl ``recommend``) and whether S1 used each named
    card / tool before its next goal (an s2's [goal ...] after the record; calls.jsonl) -> {"n", "skipped" (goals
    that needed nothing: no call), "timeouts", "errors", "items", "used", "names": {"<kind> <name>": [named, used]}},
    or None when none was made or skipped."""
    msgs = [m for m in read_jsonl(Path(d) / "messages.jsonl") if m.get("role") == S1]
    recs = [m for m in msgs if "recommend" in m and not m["recommend"].get("dropped")]   # (dropped: never reached S1)
    if not recs:
        return None
    goals = [m["time"] for m in msgs if str(m.get("inbound", "")).startswith("[goal")
             and m.get("from") not in ("orchestrator", "queue")]
    calls = [c for c in read_jsonl(Path(d) / "calls.jsonl") if c.get("role") == S1]
    out, names = Counter(), {}
    for m in recs:
        r, end = m["recommend"], next((t for t in goals if t > m["time"]), float("inf"))
        if r.get("skipped"):                             # (a tool call's goal-closed: not counted)
            out.update(skipped=r["skipped"] == "no-need")
            continue
        out.update(n=1, timeouts=bool(r.get("timeout")), errors=bool(r.get("error")))
        for kind, name in r.get("items") or ():
            hit = any(used(kind, name, c) for c in calls if m["time"] <= c["time"] < end)
            out.update(items=1, used=hit)
            named = names.setdefault(f"{kind} {name}", [0, 0])
            named[0], named[1] = named[0] + 1, named[1] + hit
    return {k: out[k] for k in COUNTS} | {"names": names}


def merged(summaries):
    """Several episodes' summaries in one (None: none made)."""
    summaries = [s for s in summaries if s]
    if not summaries:
        return None
    total, named, used = Counter(), Counter(), Counter()
    for s in summaries:
        total.update({k: s.get(k, 0) for k in COUNTS})          # (one from before "skipped": none)
        named.update({k: n for k, (n, _) in s["names"].items()})
        used.update({k: u for k, (_, u) in s["names"].items()})
    return {k: total[k] for k in COUNTS} | {"names": {k: [named[k], used[k]] for k in named}}


def report(s, never=False):
    """One line of a summary: the writer's trace (a round: what was named and not used then) or stats (``never``:
    named over the run and never used)."""
    unused = {k: named - hit for k, (named, hit) in s["names"].items() if (not hit if never else named > hit)}
    return ("Recommendations (a line naming cards / tools that may help, after a goal, a failed action or tool call): "
            f"{s['n']} made, {s.get('skipped', 0)} skipped (a goal that only resets / parks the arms or reports), "
            f"{s['timeouts']} timed out, {s['errors']} failed; {s['used']}/{s['items']} named cards and tools "
            "used before the next goal" + (f"; {'never' if never else 'named but not'} used: " + ", ".join(
                f"{k} ({n}x)" for k, n in sorted(unused.items(), key=lambda kv: -kv[1])) if unused else ""))
