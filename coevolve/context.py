"""Context clearing of a long session, for Codex and Claude.

Every clear is one prompt-cache miss, so it is one big clear, rarely: only when the session's last model call read
>= ``trigger_tokens`` of input and the estimate (text chars / 3, IMAGE_TOKENS per image, thinking by its tokens or
length) saves >= ``min_saving_tokens``.  Clear context between goals while S1 is idle
(orchestrator.maybe_clear_s1) and when a session is resumed (orchestrator.options, CodexClient.connect).

Untouched: the system prompt, S1's goals ("[goal] ..."), the session's own text, the newest ``keep_results`` tool
results, the newest ``keep_scripts`` Codex exec scripts (the other tool calls' input), the newest ``keep_images``
images, the latest queue report and those holding a kept image, ToolSearch results (tool_reference blocks: a
discovered tool stays loaded only while its result is in the history), compaction summaries, the CLI's system
reminders.  Replaced: older tool result text by ``[cleared: <tool> result, <N> chars]``, older exec scripts by
``// [script cleared: <N> chars]``, each run of older queue reports (no goal between them) by one line in the last
one's message, ``[queue reports #a–#b: <n> actions, all ok]`` or ``..., <k> failed: #i <tool> <arm>: FAILED <code>;
...]`` (the run's other messages go, their images with them), older images by ``[image cleared: <path>]`` (a Read
picture, else ``[image cleared]``), and with ``clear_thinking`` the thinking of every turn before the last.  Claude
(``clear_transcript``): the CLI's JSONL rewritten, the client reconnects on it; dropped lines (signed thinking, which
cannot be edited; collapsed reports) go and their children are re-linked.  Codex (``clear_items``): the transcript's
items, reasoning items dropped, injected into a new thread (codex.py).
"""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
import re

DEFAULTS = {"trigger_tokens": 100000, "min_saving_tokens": 30000, "keep_results": 3, "keep_scripts": 3,
            "keep_images": 1, "clear_thinking": True}
IMAGE_TOKENS = 1000                   # estimated input tokens per image
REASONING_CHARS = 40  # Encrypted characters per token, for estimating compaction savings.
REPORT = "[queue report]"
FROM = re.compile(r"\[(?:goal|goal update|from [^\]]+)\]")  # a goal (reports held for it are joined into its text)
TEXTS = ("text", "input_text", "inputText")
IMAGES = ("image", "input_image", "inputImage")
THINKING = ("thinking", "redacted_thinking")
LINKS = ("parentUuid", "logicalParentUuid", "leafUuid")


def settings(config):
    """config ``context_clear`` with its defaults, or None (no clearing)."""
    cfg = (config or {}).get("context_clear")
    return {**DEFAULTS, **cfg} if isinstance(cfg, dict) else None


def summary(stats):
    """One line for the console."""
    return (f"cleared ~{stats['est_removed']} of {stats.get('tokens_before', '?')} tokens: {stats['results']} tool "
            f"results, {stats['scripts']} scripts, {stats['reports']} reports, {stats['images']} images, "
            f"{stats['thinking']} thinking")


def short(tool):
    return str(tool or "tool").rsplit("__", 1)[-1]


def result_stub(tool, chars, path=None):
    return f"[cleared: {short(tool)} result, {chars} chars]" + (
        f" — Read {path} again if needed" if short(tool) == "Read" and path else "")


def image_stub(path=None):
    return f"[image cleared: {path}]" if path else "[image cleared]"


def run_line(texts):
    """A run of queue reports as one line: their numbers, how many, the failed ones (#i <tool> <arm>: FAILED <code>)."""
    firsts = [t.partition("\n")[0][len(REPORT):].strip() for t in texts]
    failed = [": ".join(f.split(": ")[:2]) for f in firsts if ": FAILED" in f]
    ids = firsts[0].split()[0] + (f"–{firsts[-1].split()[0]}" if len(firsts) > 1 else "")
    return f"[queue reports {ids}: {len(firsts)} action{'s' * (len(firsts) > 1)}, " + (
        f"{len(failed)} failed: {'; '.join(failed)}]" if failed else "all ok]")


def chars(content):
    """The text of a message's or a tool result's content (a string or a list of blocks)."""
    return len(content) if isinstance(content, str) else sum(
        len(c.get("text") or "") for c in content if isinstance(c, dict) and c.get("type") in TEXTS) \
        if isinstance(content, list) else 0


def is_report(text):
    return isinstance(text, str) and text.startswith(REPORT) and not FROM.search(text)


class Plan:
    """One clear: the session's tool results, exec scripts, user messages and images, oldest first, registered by a
    backend's walk (``at`` = the line / item they are on); ``apply()`` replaces what does not stay, in place, and notes
    the lines it changed and those to drop."""

    def __init__(self, cfg):
        self.cfg, self.at, self.msg, self.report = cfg, None, None, None
        self.results, self.texts, self.images, self.scripts = [], [], [], []
        self.changed, self.dropped, self.removed = set(), set(), 0
        self.counts = {"results": 0, "scripts": 0, "reports": 0, "images": 0, "thinking": 0}

    def message(self, msg):
        """A user message (None: one not to collapse); its first text (``text``) says what it is."""
        self.msg, self.report = msg, None

    def result(self, holder, key, tool, path, text_type):
        """A tool result: holder[key] (a string or a list of blocks); ``path``: the file a Read read."""
        content = holder.get(key)
        images = [c for c in content if isinstance(c, dict) and c.get("type") in IMAGES] \
            if isinstance(content, list) else []
        self.results.append((holder, key, tool, path, images, text_type, self.at))
        for block in images:
            self.images.append((block, path, text_type, self.at))

    def text(self, holder, key):
        """A user message's text: its first registers the message, a queue report or None (a goal etc.: it ends a run
        of reports)."""
        if self.msg is not None:
            self.report = [self.msg, holder, key, [], self.at] if is_report(holder[key]) else None
            self.texts.append(self.report)
            self.msg = None

    def image(self, block, text_type):
        self.images.append((block, None, text_type, self.at))
        if self.report:
            self.report[3].append(block)

    def thinking(self, tokens):
        self.removed += tokens
        self.counts["thinking"] += 1

    def apply(self):
        old = self.results[:max(0, len(self.results) - self.cfg["keep_results"])]
        stay = {id(b) for r in self.results[len(old):] for b in r[4]}
        stay |= {id(i[0]) for i in self.images[max(0, len(self.images) - self.cfg["keep_images"]):]}
        for holder, key, tool, path, _, text_type, at in old:
            content, n = holder.get(key), chars(holder.get(key))
            stub = result_stub(tool, n, path)
            if n > len(stub):
                holder[key] = stub if isinstance(content, str) else [{"type": text_type, "text": stub}] + [
                    c for c in content if not (isinstance(c, dict) and c.get("type") in TEXTS)]
                self.count("results", (n - len(stub)) // 3, at)
        for item, at in self.scripts[:max(0, len(self.scripts) - self.cfg["keep_scripts"])]:
            n, stub = len(item["input"]), f"// [script cleared: {len(item['input'])} chars]"
            if n > len(stub):
                item["input"] = stub
                self.count("scripts", (n - len(stub)) // 3, at)
        reports = [r for r in self.texts if r]                     # the latest and those with a kept image stay
        keep = {id(r) for r in reports if r is reports[-1] or any(id(b) in stay for b in r[3])}
        for old, run in itertools.groupby(self.texts, lambda r: bool(r) and id(r) not in keep):
            if old:
                self.collapse(list(run))
        for block, path, text_type, at in self.images:
            if id(block) not in stay:
                block.clear()
                block.update(type=text_type, text=image_stub(path))
                self.count("images", IMAGE_TOKENS, at)

    def collapse(self, run):
        """A run of older queue reports -> one line in the last one's message; the others' messages are dropped."""
        line = run_line([holder[key] for _, holder, key, _, _ in run])
        msg, holder, key, _, at = run[-1]
        self.count("reports", (sum(chars(r[0]["content"]) for r in run) - len(line)) // 3, at, len(run))
        holder[key] = line
        if holder is not msg:
            msg["content"] = [holder]
        self.dropped.update(r[4] for r in run[:-1])

    def count(self, kind, tokens, at, n=1):
        self.counts[kind] += n
        self.removed += tokens
        self.changed.add(at)

    def stats(self, before=None):
        return {**({"tokens_before": before} if before is not None else {}), "est_removed": self.removed,
                **self.counts}


# -- Claude: the CLI's session JSONL ---------------------------------------------------------------------------------
def transcript_tokens(path):
    """The input of the session's last model call (input + cache read + cache write of its last assistant line)."""
    try:
        lines = Path(path).read_bytes().splitlines()
    except OSError:
        return 0
    for raw in reversed(lines):
        if b'"assistant"' in raw and b'"usage"' in raw:
            try:
                entry = json.loads(raw)
            except ValueError:
                continue
            usage = (entry.get("message") or {}).get("usage") if entry.get("type") == "assistant" else None
            tokens = sum((usage or {}).get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens",
                                                             "cache_creation_input_tokens"))
            if tokens:
                return tokens
    return 0


def _transcript_entry(line):
    try:
        entry = json.loads(line)
    except ValueError:
        return None
    return entry if isinstance(entry, dict) else None


def _block_type(block):
    return block.get("type") if isinstance(block, dict) else None


def _user_content(plan, msg, uses):
    """Register user content and return whether this line starts a turn."""
    content = msg.get("content")
    if isinstance(content, str):
        plan.message(msg)
        plan.text(msg, "content")
        return True
    if not isinstance(content, list):
        return False
    # Never collapse a message that contains a result, even if its text looks like a queue report.
    plan.message(None if any(_block_type(b) == "tool_result" for b in content) else msg)
    starts_turn = False
    for block in content:
        kind = _block_type(block)
        if kind == "tool_result":
            tool, args = uses.get(block.get("tool_use_id"), (None, {}))
            inner = block.get("content")
            references = isinstance(inner, list) and any(_block_type(b) == "tool_reference" for b in inner)
            if tool != "ToolSearch" and not references:
                plan.result(block, "content", tool, args.get("file_path") if tool == "Read" else None, "text")
            continue
        starts_turn = True
        if kind == "text":
            plan.text(block, "text")
        elif kind == "image":
            plan.image(block, "text")
    return starts_turn


def _clear_thinking(plan, entries, lines, last_turn):
    seen = set()
    for i in sorted(lines):
        if i >= last_turn:
            break
        msg = entries[i]["message"]
        if msg.get("id") not in seen:  # Multiple lines from one API message share its usage.
            seen.add(msg.get("id"))
            tokens = ((msg.get("usage") or {}).get("output_tokens_details") or {}).get("thinking_tokens")
            plan.thinking(tokens or sum(len(b.get("thinking") or "") for b in msg["content"]
                                        if isinstance(b, dict)) // 3)
        msg["content"] = [b for b in msg["content"] if _block_type(b) not in THINKING]
        plan.changed.add(i)
        if not msg["content"]:
            plan.dropped.add(i)


def _transcript_plan(entries, cfg):
    """Only edit the active history after the last compact boundary."""
    start = 1 + max((i for i, e in enumerate(entries) if e and e.get("subtype") == "compact_boundary"), default=-1)
    plan, uses, thinking, last_turn = Plan(cfg), {}, set(), start
    for i in range(start, len(entries)):
        entry, plan.at = entries[i], i
        msg = entry.get("message") if entry else None
        if not isinstance(msg, dict) or entry.get("isMeta") or entry.get("isCompactSummary"):
            continue
        if entry.get("type") == "user" and _user_content(plan, msg, uses):
            last_turn = i
        elif entry.get("type") == "assistant" and isinstance(msg.get("content"), list):
            for block in msg["content"]:
                kind = _block_type(block)
                if kind == "tool_use":
                    uses[block.get("id")] = (block.get("name"), block.get("input") or {})
                elif kind in THINKING:
                    thinking.add(i)
    plan.apply()
    if cfg["clear_thinking"]:
        _clear_thinking(plan, entries, thinking, last_turn)
    return plan


def _transcript_lines(raw, entries, plan):
    """Relink children of dropped entries and serialize only the changed lines."""
    parent = {entries[i]["uuid"]: entries[i].get("parentUuid") for i in plan.dropped if entries[i].get("uuid")}
    for i, (line, entry) in enumerate(zip(raw, entries)):
        if i in plan.dropped:
            continue
        for key in LINKS if entry else ():
            while entry.get(key) in parent:
                entry[key] = parent[entry[key]]
                plan.changed.add(i)
        if i in plan.changed:
            if "toolUseResult" in entry:
                entry["toolUseResult"] = scrub(entry["toolUseResult"])
            line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
        yield line + "\n"


def clear_transcript(path, cfg, write=True):
    """Plan a clear and replace the transcript atomically when both token thresholds are met."""
    path = Path(path)
    before = transcript_tokens(path)
    if before < cfg["trigger_tokens"]:
        return None
    raw = path.read_text(errors="replace").splitlines()
    entries = [_transcript_entry(line) for line in raw]
    plan = _transcript_plan(entries, cfg)
    stats = plan.stats(before)
    if stats["est_removed"] < cfg["min_saving_tokens"]:
        return None
    if not write:
        return stats

    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text("".join(_transcript_lines(raw, entries, plan)))
        os.chmod(tmp, path.stat().st_mode)
        tmp.replace(path)
    except OSError:
        tmp.unlink(missing_ok=True)
        return None
    return stats


def scrub(value):
    """The CLI's ``toolUseResult`` (its UI's copy of a result) on a changed line: images and long strings out, as in
    the message."""
    if isinstance(value, list):
        return [scrub(x) for x in value]
    if isinstance(value, dict):
        return {"type": "text", "text": image_stub()} if value.get("type") == "image" else \
            {k: scrub(v) for k, v in value.items()}
    return "[cleared]" if isinstance(value, str) and len(value) > 256 else value


# -- Codex: the transcript's response items ------------------------------------------------------------------------------
def codex_tokens(path):
    """The input of the thread's last model call: the transcript's last token_count event."""
    try:
        lines = Path(path).read_bytes().splitlines()
    except OSError:
        return 0
    for raw in reversed(lines):
        if b'"token_count"' in raw:
            try:
                info = (json.loads(raw).get("payload") or {}).get("info") or {}
                return int((info.get("last_token_usage") or {}).get("input_tokens") or 0)
            except (ValueError, AttributeError, TypeError):
                continue
    return 0


def clear_items(items, cfg):
    """A Codex thread's history (codex.transcript_items) cleared.  -> (new items, stats without tokens_before)."""
    items = json.loads(json.dumps(list(items)))
    plan, calls = Plan(cfg), {}
    for i, item in enumerate(items):
        plan.at, kind = i, item.get("type")
        if kind == "custom_tool_call":                        # an exec script
            plan.scripts.append((item, i))
        if kind in ("function_call", "custom_tool_call"):
            name, args = item.get("name"), {}
            if name == "cohere":                                 # our dispatcher: the tool is in its arguments
                try:
                    call = json.loads(item.get("arguments") or "{}")
                    name, args = call.get("name") or name, dict(call.get("args") or {})
                except (ValueError, TypeError, AttributeError):
                    pass
            calls[item.get("call_id")] = (name, args)
        elif kind == "message" and item.get("role") == "user" and isinstance(item.get("content"), list):
            plan.message(item)
            for block in item["content"]:
                if block.get("type") == "input_text":
                    plan.text(block, "text")
                elif block.get("type") in IMAGES:
                    plan.image(block, "input_text")
        elif str(kind).endswith("_output"):
            key = "contentItems" if "contentItems" in item else "output"
            tool, args = calls.get(item.get("call_id"), (None, {}))
            plan.result(item, key, tool, args.get("file_path") if tool == "Read" else None,
                        "inputText" if key == "contentItems" else "input_text")
    plan.apply()
    last_turn = max((i for i, x in enumerate(items) if x.get("type") == "message" and x.get("role") == "user"),
                    default=0) if cfg["clear_thinking"] else 0
    kept = []
    for i, item in enumerate(items):
        if item.get("type") == "reasoning" and i < last_turn:         # encrypted: ~40 chars an input token
            plan.thinking(len(item.get("encrypted_content") or "") // REASONING_CHARS + sum(
                len(s.get("text") or "") for s in item.get("summary") or () if isinstance(s, dict)) // 3)
        elif i not in plan.dropped:
            kept.append(item)
    return kept, plan.stats()
