"""Ordered in-process messages between S2 and the shared S1 executor.

The first send opens a goal. Further sends update that goal until done.
Queue receipts, recommendations and updates share one delivery order. S1
cannot close a goal while a receipt or an unread update is pending. A
phase timeout interrupts S1 and cancels motion via stop.
"""
from __future__ import annotations

import asyncio
import contextlib
import re
import time

from claude_agent_sdk import AssistantMessage, ResultMessage, SystemMessage, ToolResultBlock, UserMessage

UNREAD_GRACE_S = 15.0   # a turn ended with a message unread, and no new turn read it in this long: nudge
# another agent named in a message to S1 (it knows none), in any case: refused (a word containing one -- "reagent",
# "XS2", "s2_cap" -- is no name; a false refusal costs the s2 one rephrase)
NAMES = re.compile(r"\b(?:s2|agent[\s_-]*[ab]|system[\s_-]?2)\b", re.I)
WITHDRAWN = "(The previous goal was withdrawn.) "

DESCRIPTIONS = {
    "send_to_s1": "Send S1 (the executor that moves the robot) its next goal, or extra guidance for the goal it is "
                  "working on. Returns at once. S1 sees only the text, as [goal] ... (or [goal update] ... while a "
                  "goal is open), and knows no other agent, so never name Agent A, Agent B, S2 or System 2 in it. The "
                  "outcome arrives later as [S1 done: ok|partial|failed] with any progress, blocker and suggestion, "
                  "or [S1 error].",
    "send_to_b": "Select an available task by its original number (task). B gets the full entry automatically. "
                 "Calling again replaces the selection.",
}
TASK_SCHEMA = {"type": "object", "required": ["task"], "additionalProperties": False,
               "properties": {"task": {"type": "integer", "minimum": 1}}}
FEEDBACK = ("progress", "blocker", "suggestion")
MAX_FEEDBACK = 240
DONE = ("Report the goal status: ok, partial or failed. Partial requires a nonempty progress field. "
        f"Feedback fields progress, blocker and suggestion are limited to {MAX_FEEDBACK} characters each. "
        "Wait for all queue reports before calling done.")
DONE_SCHEMA = {"type": "object", "required": ["status"], "additionalProperties": False, "properties": {
    "status": {"type": "string", "enum": ["ok", "partial", "failed"]},
    **{key: {"type": "string", "maxLength": MAX_FEEDBACK} for key in FEEDBACK}}}


async def none(goal):
    return "", None


def session_cost(previous, reported):
    """Costs are cumulative per session. Missing reports mean unknown spend."""
    return None if reported is None else max(previous or 0.0, reported)


def cost_delta(current, previous):
    return None if current is None or previous is None else max(0.0, current - previous)


def sum_cost(*amounts):
    return None if None in amounts else sum(amounts)


class Bus:
    def __init__(self, cancel_motion, logger=None, queue_busy=None, hint=None, nudge=None, max_nudges=2):
        self.cancel_motion = cancel_motion    # sync callable: stop the action queue, cancel the robot's motion
        self.queue_busy = queue_busy or (lambda: False)   # S1's action queue runs, waits or has reports on the way
        self.hint = hint or none                          # async (goal) -> (the recommender's line or "", record)
        self.notice = nudge or (lambda: "[goal] still open")   # -> the nudge for a turn that ended with the goal open
        self.max_nudges, self.nudges = max_nudges, 0      # nudges for the open goal
        self.in_turn = False                  # S1 is inside a turn (or a message that starts one is on its way)
        self.unread = False                   # a message went into S1's running turn after its last tool round
        self.advice = False                   # ... an advisory one (report(advisory)): a turn end waits, done does not
        self.joined = False                   # ... into a running Codex turn (steered): read before that turn ends
        self.finishing = False                # the current turn's goal closed already (done or stop)
        self.waiting = None                   # goal open, turn over: nudge from this monotonic time (overdue)
        self.held = []                        # queue reports that came while no goal was open
        self.withdrawn = False                # the last goal was closed by a stop: the next one says so
        self.logger = logger
        self.s1 = None                        # S1's connected ClaudeSDKClient
        self.s2 = {}                          # role -> connected client of the current phase's s2
        self.on_deliver = None                # callable: something went to the s2 (it has a turn to run)
        self.busy, self.sender = False, None  # a goal is open, S1 works for ``sender``
        self.session_id, self.cost = None, 0.0
        self.clock = None                     # (start monotonic, limit minutes) while B.s2 solves
        self.choices = {}                     # task number -> task text for this episode
        self.to_b = ""                        # B's full task, delivered in its first message
        self.item = None                      # the number of A's chosen task in its list (send_to_b's task)
        self.sent = {}                        # role -> delivered send_to_s1 calls this episode (exact)
        self.last = None                      # (role, message) of the last message delivered to S1
        self.goal = None                      # (the message that opened S1's goal, its latest update or None)
        self.order = asyncio.Event()          # set: the last message to S1 that waited (in_order) went
        self.order.set()
        self.news = ""                        # goes with the next goal, after it (the library's changelog, s1_news)
        self.on_news = None                   # callable: the news went (library.s1_news: S1 saw that library)

    @property
    def active(self):
        """A goal is open or S1 is inside a turn."""
        return self.busy or self.in_turn

    def attach(self, client):
        """S1's (re)connected client: no turn runs in it yet."""
        self.s1, self.in_turn, self.unread, self.advice, self.joined, self.finishing = client, *[False] * 5

    async def query_s1(self, content):
        """Send text or a sequence of content blocks."""
        async def one():
            yield {"type": "user", "message": {"role": "user", "content": content}, "parent_tool_use_id": None}
        await self.s1.query(content if isinstance(content, str) else one())
        self.in_turn = True

    async def send(self, role, message):
        if self.s1 is None:
            return "S1 is not available", True
        if not isinstance(message, str) or not message.strip():
            return "a goal requires a nonempty message", True
        if found := NAMES.search(message):
            return ("not delivered: S1 sees only the goal text and knows no other agent; rephrase it without naming "
                    f"Agent A, Agent B, S2 or System 2 (found {found[0]!r})"), True
        phase = self.s2                                     # a new dict when the sender's phase ends
        async with self.in_order(self.hint(message)) as (hint, record):   # first: the state below is the delivery's
            if self.s1 is None or self.s2 is not phase:     # meanwhile: S1 lost, the phase over (no goal after it)
                return "not delivered: " + ("S1 is not available" if self.s1 is None else "the phase has ended"), True
            update = self.busy
            text = "[goal update] " if update else "[goal] " + (WITHDRAWN if self.withdrawn else "")
            text = "\n".join(filter(None, (text + message, hint)))   # what S1 sees (the hint line too)
            text = "\n\n".join(filter(None, (text, self.news)))   # after the goal: it starts with "[goal" (profile.py)
            saved = self.busy, self.sender, self.unread
            # set before the query: a turn start the query itself reports (Codex: init at once) must not be overridden
            self.busy, self.sender, self.unread = True, role, self.unread or self.in_turn
            try:
                await self.query_s1("\n\n".join([*self.held, text]))  # held reports were logged as they came
            except Exception as error:                        # noqa: BLE001 -- the s2 sees the failure
                self.busy, self.sender, self.unread = saved
                return f"not delivered: {error}", True
            news, self.held, self.withdrawn, self.waiting, self.nudges, self.news = self.news, [], False, None, 0, ""
            self.sent[role] = self.sent.get(role, 0) + 1
            self.last = (role, message)
            self.goal = (self.goal[0], message) if update and self.goal else (message, None)
            if news and self.on_news:                     # last: the delivery's state is whole whatever it raises
                try:
                    self.on_news()
                except OSError as error:                  # told again next episode
                    print(f"  [bus] the library update went to S1, recording it failed: {error!r}")
            if self.logger:
                self.logger.sender = role
                self.logger.message("S1", {"inbound": text, "from": role})
                if record:                                    # after its goal: S1's use of it is counted from here
                    self.logger.message("S1", {"recommend": record})
        return ("delivered as an update of S1's open goal" if update else "delivered as S1's new goal"), False

    @contextlib.asynccontextmanager
    async def in_order(self, hint):
        """A message to S1 that waits for its recommendation (``hint``: (line, record)): the block delivers it once
        the recommendation is in and every message before it (``in_order`` too) went: messages reach S1 in the order
        they came (a goal update never overtakes an earlier failed report)."""
        before, self.order = self.order, asyncio.Event()
        mine = self.order
        try:
            got = await hint
            await before.wait()
            yield got
        finally:
            mine.set()

    async def send_b(self, role, task):
        """Only the original task text can be passed to B."""
        if role != "A.s2" or type(task) is not int or task not in self.choices:
            return f"Invalid task. Choose one of these numbers: {list(self.choices)}", True
        self.to_b, self.item = self.choices[task], task
        return "saved: B gets it as its first message", False

    async def stop(self, reason=""):
        """The orchestrator's stop (a phase ends): close the open goal, interrupt S1's turn, cancel the robot's
        motion."""
        if self.busy and self.s1 is not None:
            if self.logger:
                self.logger.message("S1", {"inbound": f"stopped: {reason}", "from": "orchestrator"})
            self.close("withdrawn")                           # reports from now on wait for the next goal
            self.withdrawn = True
            if self.in_turn:
                try:
                    await asyncio.wait_for(self.s1.interrupt(), 30)
                except Exception as error:                    # noqa: BLE001
                    print(f"  [bus] interrupt failed: {error!r}")
        await asyncio.to_thread(self.cancel_motion)
        print(f"  [bus] S1 stopped: {reason}")

    async def done(self, status, **feedback):
        """S1's ``done``: close the open goal and tell its sender.  -> (text for S1, is_error)."""
        if not self.busy:
            return "no goal is open: nothing to close", True
        if status not in DONE_SCHEMA["properties"]["status"]["enum"]:
            return 'status must be "ok", "partial" or "failed"', True
        if extra := feedback.keys() - FEEDBACK:
            return f"unexpected field(s): {', '.join(sorted(extra))}", True
        details = {}
        for key in FEEDBACK:
            value = feedback.get(key, "")
            if not isinstance(value, str) or len(value) > MAX_FEEDBACK:
                return f"{key} must be a string of at most {MAX_FEEDBACK} characters", True
            if clean := " ".join(value.split()):
                details[key] = clean
        if status == "partial" and "progress" not in details:
            return "partial requires progress describing what was achieved", True
        if self.queue_busy():
            return ("not closed: your action queue still runs or its reports are on the way. Wait for the reports "
                    "(each arrives as a message) or cancel the actions with queue(stop=true), then call done."), True
        if self.unread:                       # it comes with this refusal's tool round (Codex: steered in)
            self.unread = False
            return ("not closed: a message came after your last tool call; it arrives right after this reply. Read "
                    "it, then call done again now, in this same turn."), True
        lines = [f"{key}: {value}" for key, value in details.items()]
        await self.deliver(f"done: {status}", "\n".join(lines))
        return "goal closed. End your turn now; the next goal arrives as a message.", False

    async def report(self, text, image=None, extra_images=(), hint="", advisory=False):
        """A queued action's end report (``image``: base64 JPEG; ``extra_images``: [(label, base64 JPEG)] from visual
        post-motion hooks; ``hint``: a line after its text, in a block of its own, so the text stays the report file's):
        into S1's turn, or a new turn while a goal is open; else held for the next goal.
        ``advisory`` (the recommender's line on a failed tool call): unread, ``done`` does not wait for it (a turn end
        does: ``advice``).  -> True when pushed."""
        if self.s1 is None or not self.busy:
            self.held.append(text)                    # without the hint: the goal it was for is gone
            return False
        content = [{"type": "text", "text": text}] + ([{"type": "text", "text": hint}] if hint else [])
        if image:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image}})
        for label, b64 in extra_images or ():
            if b64:
                content.append({"type": "text", "text": f"[{label}]"})
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
        if advisory:                                # mid-turn: read at its next tool round, else in a new turn
            self.advice = self.advice or self.in_turn
        else:
            self.unread = self.unread or self.in_turn
        await self.query_s1(content)                # (set first, as in send())
        return True

    async def feed(self, msg):
        """One message from S1's session: track its turn; at a turn end with the goal open, wait (its queue runs, a
        message is unread), nudge it, or close the goal on an error."""
        if isinstance(msg, AssistantMessage):
            self.in_turn = True
        elif isinstance(msg, SystemMessage) and msg.subtype == "init":
            # a turn starts (the CLI's init comes first, long before a thinking model's first block): it takes in
            # everything sent so far; what comes from now on waits for its next tool round.  Codex steering: the
            # message joined the running turn, read at its next sampling, never left for a new turn
            if (msg.data or {}).get("steered"):
                self.joined = True
            else:
                self.unread = self.advice = self.joined = self.finishing = False
            self.in_turn, self.waiting = True, None
        elif isinstance(msg, UserMessage) and isinstance(msg.content, list) and any(
                isinstance(b, ToolResultBlock) for b in msg.content):
            self.unread = self.advice = self.joined = False   # a tool round: the CLI sends what came with it
        elif isinstance(msg, ResultMessage):
            self.in_turn = False
            self.session_id = msg.session_id or self.session_id
            self.cost = session_cost(self.cost, msg.total_cost_usd)
            unread, finishing = (self.unread or self.advice) and not self.joined, self.finishing
            self.unread = self.advice = self.joined = self.finishing = False
            if not self.busy:
                return                                        # no goal open (done / stop / error): nothing to say
            if finishing:                         # the next goal arrived before the previous turn ended
                self.waiting = time.monotonic() + UNREAD_GRACE_S
                return
            if msg.is_error or msg.subtype != "success":
                reason = msg.subtype if msg.subtype != "success" else "error"
                if msg.api_error_status:
                    reason += f" (HTTP {msg.api_error_status})"
                await self.deliver("error", f"{reason}: {msg.result or '; '.join(msg.errors or []) or 'no detail'}")
                return
            if unread:
                self.waiting = time.monotonic() + UNREAD_GRACE_S
            elif self.queue_busy():                           # its next report starts a new turn
                self.waiting = 0.0
            else:
                await self.nudge()

    async def overdue(self):
        """The goal is open and S1's turn ended while it waited -- for an unread message that started no new turn in
        UNREAD_GRACE_S (it was read at a tool round after all), or for its queue, now through without a report
        starting a turn (its tool_server died): nudge it."""
        if self.waiting is None or self.in_turn or not self.busy:
            return
        if time.monotonic() >= self.waiting and not self.queue_busy():
            await self.nudge()

    async def nudge(self):
        """S1's turn ended with the goal open and nothing to wait for: a runtime notice (a new turn); after
        ``max_nudges`` of them the goal closes with an error."""
        self.waiting = None
        if self.s1 is None:
            return
        if self.nudges >= self.max_nudges:
            await self.deliver("error", "S1 stopped without calling done")
            return
        self.nudges += 1
        text = self.notice()
        await self.query_s1(text)
        if self.logger:
            self.logger.message("S1", {"inbound": text, "from": "orchestrator"})

    def close(self, how):
        """The goal closes (``how``: "done: ok", "error", "withdrawn", ...): S1 works for nobody now (logged)."""
        if self.busy and self.logger:                         # the end of S1's work for the sender (profile)
            self.logger.message("S1", {"goal_closed": how})
        self.finishing = self.in_turn
        self.busy, self.waiting, self.nudges = False, None, 0

    async def deliver(self, kind, text=""):
        """Close the goal; its sender gets "[S1 <kind>] <text>" (B solving: with the clock)."""
        sender = self.sender
        self.close(kind)
        target = self.s2.get(sender)
        head = f"[S1 {kind}]"
        if self.clock and sender == "B.s2":
            head += f" ({(time.monotonic() - self.clock[0]) / 60:.1f}/{self.clock[1]:g} min elapsed)"
        if target is None:
            print(f"  [bus] {head} for {sender} not delivered (no such session now): {text[:160]}")
            return
        if self.on_deliver:
            self.on_deliver()
        separator = "\n" if kind.startswith("done:") else " "
        message = separator.join((head, text)).strip()
        await target.query(message)
        print(f"  [bus] {message[:200]} -> {sender}")
        if self.logger:
            self.logger.message("bus", {"to": sender, "text": message})

    def server(self, role, to_b=False):
        """The ``bus`` MCP server for the s2 session ``role``: ``send_to_s1``; A's in the build phase (``to_b``) also
        ``send_to_b`` (B's task is read once, after build)."""
        from claude_agent_sdk import create_sdk_mcp_server, tool

        def wrap(call, key):
            async def handle(args):
                text, is_error = await call(role, args[key])
                return {"content": [{"type": "text", "text": text}], "is_error": is_error}
            return handle
        tools = [tool("send_to_s1", DESCRIPTIONS["send_to_s1"], {"message": str})(wrap(self.send, "message"))]
        if role == "A.s2" and to_b:
            tools.append(tool("send_to_b", DESCRIPTIONS["send_to_b"], TASK_SCHEMA)(wrap(self.send_b, "task")))
        return create_sdk_mcp_server("bus", tools=tools)

    def goal_server(self):
        """Expose the goal completion tool without deferring its schema."""
        from claude_agent_sdk import create_sdk_mcp_server, tool

        async def handle(args):              # the SDK checks DONE_SCHEMA before the handler runs
            text, is_error = await self.done(**args)
            return {"content": [{"type": "text", "text": text}], "is_error": is_error}
        return {**create_sdk_mcp_server("goal", tools=[tool("done", DONE, DONE_SCHEMA)(handle)]), "alwaysLoad": True}
