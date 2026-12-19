"""Evolve the shared library in a separate working copy.

The writer sees bounded episode summaries. A tool check and a read-only
review precede every merge. Rejected changes stay out of the library.
Accepted changes are reconciled with concurrent edits at episode boundaries.
"""
from __future__ import annotations

import asyncio
from collections import Counter
import functools
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import traceback

from tool_server import lookup

from . import decisions, egress, fleet, library, profile, recommend
from .hooks import CARDS, REVIEW, REVIEWER, S1, S2_SKILL, WRITE, WRITER
from .orchestrator import summarize

S1_TRACE, S2_TRACE = "s1_trace.md", "s2_trace.md"   # logs/<round>/: S1's, A's and B's records, for the writer
S2 = ("A.s2", "B.s2")
PATCH = "writer.patch"       # logs/<a cycle's last round>/: the writer's change as a diff
RESULT = "writer.json"       # ... and what became of it
HOLD = {"reject": ("rejected", "writer.rejected.patch", "rejected: redo, see findings"),   # the reviewer's lists: the
        "defer": ("deferred", "writer.deferred.patch", "deferred: resubmit only when new rounds show the need")}
TRACE_CHARS = 120_000        # a round's trace at most (its raw logs: 0.3-0.6 MB)
IDLE_S = 5.0                 # the trace marks arm idle gaps this long or longer
FAILURES = 2                 # write phases in a row that did not end ok: then their rounds are dropped (covered)
COMPACT_EVERY = 1            # rounds covered between the writer's / reviewer's compactions (as S1's and S2's)
CONFLICT = ("Files of the library changed both on this robot and elsewhere in the fleet, and their merge kept the "
            "other version: a fleet merge took main's (fleet.py), or the landing of your accepted change held back "
            "its parts that conflict. This robot's side, as a diff: {}. Redo on the current version what of it is "
            "still worth having and missing there.")
DOC = "tools/tools.md"
S2_DOC = f"{library.SKILLS}/{S2_SKILL}"     # merged as a union of both sides' lines (merge3)
UNPINNED = {"pip", "setuptools", "wheel"}     # the build tools: a package's build may need a newer one (in its area)


@functools.cache
def pinned(python):
    """pip's constraints for the writer (library.PINNED): interpreter ``python``'s own packages, name==version lines,
    but ``UNPINNED``."""
    code = "import importlib.metadata as m\nfor d in m.distributions(): print(f\"{d.metadata['Name']}=={d.version}\")"
    out = subprocess.run([python, "-I", "-c", code], capture_output=True, text=True, timeout=60, check=True).stdout
    return "".join(f"{p}\n" for p in sorted(set(out.split())) if p.partition("==")[0].lower() not in UNPINNED)


def cut(text, limit):
    """``text`` on one line (whitespace collapsed), at most ``limit`` characters."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else f"{text[:limit]}… [{len(text)} chars]"


def text_of(content):
    """Extract text from a tool result without embedding image or binary data."""
    if isinstance(content, list):
        return " ".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    return content or ""
def trace(d, robot, roles=(S1,), limit=TRACE_CHARS):
    """The robot phases of ``roles`` (S1, or A and B: ``S2``) in episode dir ``d`` as one line per event: what reached
    them (goals and queue reports and their pictures; phase messages, S1's outcome of a goal), what they wrote (text; Codex: its exec scripts), each tool call with its arguments, its result (cut) and how long it
    took, the pictures of results, a goal's close -- A's and B's trace: with its time and S1's turns --, and in S1's
    the arms' idle gaps inside a goal (``IDLE_S`` or longer, both arms still).  Times in seconds from their first
    record; at most ``limit`` characters (the middle is cut)."""
    s2 = S1 not in roles
    msgs = [m for m in profile.read_jsonl(d / "messages.jsonl") if m.get("phase") in profile.ROBOT_PHASES and (
        m.get("role") in roles or m.get("to") in roles or s2 and m.get("role") == S1)]
    own = [m for m in msgs if m.get("role") in roles]
    if not own:
        return f"({' and '.join(roles)} did not work in this round.)"
    t0, rows, asked, phase, goal, single = own[0]["time"], [], {}, None, None, None
    at = lambda t: f"{t - t0:7.1f}"                                              # noqa: E731
    for m in msgs:
        t, msg = m["time"], m.get("msg") or {}
        if m.get("role") == S1 and s2:                   # S1 in A's and B's trace: each goal's time and S1's turns
            if m.get("from") in roles and goal is None:
                goal = [t, 0]
            elif goal and msg.get("type") == "AssistantMessage":
                goal[1] += 1
            elif goal and "goal_closed" in m:
                rows.append((t, f"{at(t)} goal closed: {m['goal_closed']} after {t - goal[0]:.0f} s, {goal[1]} S1 "
                                "turns"))
                goal = None
            continue
        if m["phase"] != phase:
            phase = m["phase"]
            rows.append((t, f"\n## {phase}"))
        if "to" in m:                                    # the bus: S1's outcome of a goal, to its sender
            rows.append((t, f"{at(t)} <- {cut(m.get('text', ''), 700)}"))
        elif "inbound" in m:
            pics = [i.get("path") for i in m.get("report_images") or ()]
            pics = f" [pictures: {', '.join(pics)}]" if pics else ""
            rows.append((t, f"{at(t)} <- {cut(m['inbound'], 700)}{pics}"))
        elif "exec" in m:                                # a script of one cohere call: its "->" row says it all
            single = len(rows) if m["exec"].count("tools.cohere(") == 1 else None
            rows.append((t, f"{at(t)} exec: {cut(m['exec'], 500)}"))
        elif "images" in m:
            rows.append((t, f"{at(t)}    pictures: {', '.join(m['images'])}"))
        elif "goal_closed" in m:
            rows.append((t, f"{at(t)} goal closed: {cut(m['goal_closed'], 300)}"))
        elif msg.get("type") == "AssistantMessage":
            for b in msg.get("content") or []:
                if str(b.get("text", "")).strip():
                    rows.append((t, f"{at(t)} says: {cut(b['text'], 800)}"))
                elif "name" in b and "id" in b:
                    if single is not None:
                        del rows[single]
                        single = None
                    asked[b["id"]] = t
                    args = cut(json.dumps(b.get("input"), ensure_ascii=False), 400)
                    rows.append((t, f"{at(t)} -> {b['name'].split('__')[-1]} {args}"))
        elif msg.get("type") == "UserMessage" and isinstance(msg.get("content"), list):
            for b in msg["content"]:
                if isinstance(b, dict) and "tool_use_id" in b:
                    took = f" ({t - asked[b['tool_use_id']]:.1f} s)" if b["tool_use_id"] in asked else ""
                    rows.append((t, f"{at(t)}    = {'ERROR ' if b.get('is_error') else ''}"
                                    f"{cut(text_of(b.get('content')), 400)}{took}"))
    goals = [[a, b] for _, a, b in profile.timeline(d)["windows"]] if not s2 else []
    moves = profile.motions(robot, goals[0][0], goals[-1][1]) if goals else []
    for a, b in goals:
        edges = [a, *(t for move in profile.intersect(moves, [[a, b]]) for t in move), b]
        rows += [(edges[i], f"{at(edges[i])} -- arms idle for {edges[i + 1] - edges[i]:.0f} s from here --")
                 for i in range(0, len(edges), 2) if edges[i + 1] - edges[i] >= IDLE_S]
    text = "\n".join(row for _, row in sorted(rows, key=lambda row: row[0])).strip()
    if len(text) <= limit:
        return text
    return (f"{text[:limit * 2 // 5]}\n\n[... {len(text) - limit} characters cut here: the full record is in "
            f"messages.jsonl / calls.jsonl ...]\n\n{text[-limit * 3 // 5:]}")


def stats(phases, work):
    """S1's work in a round (``phases``: phases.json; ``work``: profile.episode), counted by the bus and the logs."""
    got = sum(p.get("s1_messages") or 0 for p in phases if p.get("phase") in profile.ROBOT_PHASES)
    parts, s = [f"S1 received {got} goals and goal updates"], summarize(work["instructions"])
    if s:
        parts += [f"{s['n']} goals, avg {s['avg_s']:.0f} s per goal (received to closed)",
                  f"arms moving {s['moving_s'] / 60:.1f} min, paused (thinking, observing, waiting) "
                  f"{s['pause_s'] / 60:.1f} min ({s['pause_s'] / max(s['total_s'], 1e-9):.0%})"]
    parts += [f"{label}: " + ", ".join(f"{k} {v}" for k, v in work[key].items())
              for key, label in (("tools", "tool calls"), ("errors", "error_code")) if work[key]]
    return "Round stats (exact counts recorded by the orchestrator): " + "; ".join(parts) + "."


def part2(text):
    """tools/tools.md ``text`` -> [(tool name, chunk)]: all before its Part 2's first ``### `` subsection (name None),
    then each subsection with the tool it is about (``### <name>``)."""
    head, mark, rest = text.partition("\n## Part 2")
    first, *subs = re.split(r"(?m)^(?=### )", rest)
    return [(None, head + mark + first)] + [(re.match(r"### `?([\w.-]*)", c).group(1), c) for c in subs]


def held_back(text, live, names):
    """tools/tools.md ``text`` with the Part 2 subsections of the tools ``names`` as ``live`` has them (none: gone)."""
    old, own = dict(part2(live)), part2(text)
    out = "".join(old.get(n, "") if n in names else c for n, c in own)
    extra = "".join(old[n] for n in sorted(names - {n for n, _ in own}) if n in old)
    return out.rstrip("\n") + "\n\n" + extra if extra else out


def part(p, tools):
    """Group a tool implementation and its manual entry as a single review unit."""
    if p.startswith(DOC + "#"):
        name = p.partition("#")[2]
    else:
        name = library.tool_of(p[6:], tools) if p.startswith("tools/") else None
    return ("tool", name) if name else p


def dangling(tools, images, *libs):
    """The held tools (names) and pictures (paths) a kept file may not name: those missing from one of ``libs``."""
    return {n for n in tools if any(not {f"tools/{n}.py", f"tools/{n}/__init__.py"} & lib.keys() for lib in libs)} | {
        Path(f).name for f in images if any(f not in lib for lib in libs)}


def named(text, words):
    """The ``words`` (tools' names, pictures' file names) that ``text`` names."""
    return [w for w in sorted(words) if re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", text)]


def merge3(base, ours, theirs, union=False, prefer_live=False):
    """A 3-way merge of texts (bytes; git merge-file) -> the merged bytes, None on a conflict (or a binary file);
    ``union``: a conflict takes both sides' lines unless ``prefer_live`` keeps the live side."""
    with tempfile.TemporaryDirectory(prefix="coevolve-merge-") as tmp:
        paths = [Path(tmp) / name for name in ("ours", "base", "theirs")]
        for path, data in zip(paths, (ours, base, theirs)):
            path.write_bytes(data)
        options = ["--theirs"] if prefer_live else ["--union"] if union else []
        run = subprocess.run(["git", "merge-file", "-p", "--quiet", *options,
                              *map(str, paths)], capture_output=True)
    return run.stdout if run.returncode == 0 else None


def merge_entry(base, ours, theirs, union=False, prefer_live=False):
    """One path's 3-way merge of library entries (``contents``'s; None: none) -> (the entry, clean).  The mode: the
    one that changed (both: ours). A human edit wins conflicts, including deletions and binary changes."""
    if theirs in (base, ours):
        return ours, True
    if ours and theirs and ours[0] == theirs[0] == "file" and (base is None or base[0] == "file"):
        text = merge3(base[2] if base else b"", ours[2], theirs[2], union, prefer_live)
        if text is not None:
            return ("file", theirs[1] if base and ours[1] == base[1] else ours[1], text), True
    return theirs, prefer_live


def split_doc(lib):
    """``lib`` (a ``contents`` dict) with tools/tools.md split (``part2``): all before Part 2's subsections stays
    tools/tools.md, each subsection becomes the path tools/tools.md#<name> (its trailing blank lines dropped:
    ``join_doc`` puts one between); None when a name repeats (it cannot be split)."""
    entry = lib.get(DOC)
    if not entry or entry[0] != "file":
        return lib
    chunks = part2(entry[2].decode(errors="replace"))
    if len(dict(chunks)) < len(chunks):
        return None
    return {**{p: x for p, x in lib.items() if p != DOC}, **{
        DOC + ("" if n is None else f"#{n}"): ("file", entry[1], c.rstrip("\n").encode() + b"\n") for n, c in chunks}}


def join_doc(lib):
    """``split_doc`` undone: tools/tools.md from its parts, the subsections in ``lib``'s order."""
    subs = [p for p in lib if p.startswith(DOC + "#")]
    if not subs:
        return lib
    mode = (lib.get(DOC) or lib[subs[0]])[1]
    return {**{p: x for p, x in lib.items() if p != DOC and p not in subs},
            DOC: ("file", mode, b"\n".join(lib[p][2] for p in [DOC] * (DOC in lib) + subs))}


def refused(delta):
    """What no review lets through in a change of the library (``delta``), whatever backend made it (hooks.Gate
    checks each Edit / Write, not a Bash or another backend's edit): a link; a skill card that is not one
    (skills/s1_skills/<name>.md, lookup.read_card).  -> reasons, [] = none."""
    reasons, cards = [], f"{library.SKILLS}/{CARDS}"
    for path, data in delta.items():
        if data and data[0] == "symlink":
            reasons.append(f"{path} is a link ({data[1]}): write a file")
        elif path.startswith(f"{cards}/") and data is not None:
            name = Path(path).relative_to(cards)
            try:
                if name.suffix != ".md" or len(name.parts) != 1:
                    raise ValueError(f"cards are {cards}/<name>.md")
                lookup.read_card(Path(path), data[2].decode())
            except (ValueError, UnicodeDecodeError) as error:
                reasons.append(f"{path} is not a valid skill card: {error}")
    return reasons


def merge(out, live, rules, full=True):
    """Merge the writer's delta, including tools.md subsections, onto live. Human edits win stale conflicts
    even in s2_skill.md. A blocked change and an ordinary conflict each hold their whole part and what it
    leaves dangling, but only ordinary conflicts produce a redo patch. A single-file merge (full=False) cannot
    tell which tools and images are missing. Return delta, audit fields and patch."""
    before = out["before"]
    ours = {p: x for p, x in {**before, **out["delta"]}.items() if x is not None}
    split = [split_doc(x) for x in (before, ours, live)]
    b, o, t = (before, ours, live) if (whole := None in split) else split    # whole: tools.md not split
    deleted = {p for r in rules for p, lines in r["paths"].items() if lines is None} if full and rules else set()
    tools = {p[6:] for p in {*b, *o, *t, *deleted} if p.startswith("tools/")}
    unit = lambda p: part(p, tools)                                               # noqa: E731

    def missing(units, *libs):
        return dangling({u[1] for u in units if isinstance(u, tuple)},
                        [u for u in units if isinstance(u, str) and u.startswith(f"{library.SKILLS}/images/")], *libs)

    def references(p, x, names, old):
        if not names or not x or x[0] != "file" or not p.partition("#")[0].endswith((".py", ".md")):
            return False
        hits = named(x[2].decode(errors="replace"), names)
        if not hits or not old or old[0] != "file":
            return bool(hits)
        return named(old[2].decode(errors="replace"), hits) != hits

    delta, land, clash = library.changes(b, o), {}, set()
    stale, blocked = set(), set()
    for p, x in delta.items():
        # Untouched deleted lines merge cleanly. They must not suppress an unrelated S2 union elsewhere.
        if rules and decisions.stale(rules, p, b.get(p), t.get(p)) and (
                p not in t or decisions.stale(rules, p, b.get(p), x)):
            stale.add(p)
        entry, clean = merge_entry(b.get(p), x, t.get(p), union=p == S2_DOC, prefer_live=p in stale)
        if p in stale and entry == t.get(p) and x != entry:
            blocked.add(unit(p))
        if not clean:
            clash.add(unit(p))
        land[p] = entry if clean else x
    if rules:
        blocked.update(unit(p) for p in decisions.blocked(rules, t, land))
        blocked.update(unit(p) for p in stale if unit(p) in clash)
    for units in (blocked, clash):
        names = missing({unit(p) for p in deleted}, live) if units is blocked else set()
        while full and (units or names):
            names |= missing(units, before, live)
            more = {unit(p) for p, x in land.items() if unit(p) not in units
                    and references(p, x, names, t.get(p) if units is blocked else None)}
            if not more:
                break
            units |= more
        if whole and DOC in delta and any(isinstance(u, tuple) for u in units):
            units.add(DOC)                                # unsplit: it has the held tool's subsection too
    denied = {p for p in delta if unit(p) in blocked}
    held = sorted(p for p in delta if p not in denied and unit(p) in clash)
    for p in denied.union(held):
        del land[p]
    after, base = join_doc({p: x for p, x in {**t, **land}.items() if x is not None}), join_doc(b)
    side = join_doc({p: x for p, x in {**b, **{p: o.get(p) for p in held}}.items() if x is not None})
    mixed = sorted({p.partition("#")[0] for p in land if t.get(p) not in (b.get(p), land[p])})
    land = {p.partition("#")[0]: after.get(p.partition("#")[0]) for p in land}
    info = dict(landed=sorted(land), merged_with_live=mixed, held_conflicts=held, kept_live=sorted(stale),
                blocked=sorted(denied.union(out.get("blocked", ()))))
    return land, info, library.patch(base, library.changes(base, side)) if held else ""


class Writer:
    """The writer / reviewer cycles of one coevolve run (``orch``: its Orchestrator): ``boundary`` at each episode's
    start, ``drain`` at the run's end (``landed`` when it is cut short).  logs/.writer/state.json: the last round
    covered, the feedback for the next cycle (on the last one only), the cycle count, failed write phases in a row,
    rounds since the last compaction and the roles that ran since."""

    def __init__(self, orch):
        self.orch, self.root = orch, orch.root
        self.dir = self.root / library.WRITER_DIR
        self.work = self.dir / "work"
        self.review = self.dir / "review"         # the reviewer's cwd: nothing the writer wrote loads as its settings
        self.task = None                          # the cycle in flight (asyncio.Task)
        path = self.dir / "state.json"
        history = library.history(self.root)
        self.state = json.loads(path.read_text()) if path.exists() else {
            "covered": history[-1]["episode"] if history else None, "feedback": "", "cycles": 0, "since_compact": 0}

    def save(self):
        library.write_atomic(self.dir / "state.json", json.dumps(self.state, ensure_ascii=False, indent=1) + "\n")

    def pending(self):
        """The coevolve rounds completed since the last round covered in which S1 worked (history entries)."""
        entries = library.history(self.root)
        names = [e["episode"] for e in entries]
        start = names.index(self.state["covered"]) + 1 if self.state["covered"] in names else 0
        return [e for e in entries[start:] if e.get("s1_tool_calls")]

    async def boundary(self, ep):
        """Episode ``ep`` starts (after the fleet sync, before S1's library is recorded for it): a finished cycle lands
        (a fleet's: into main at once, ``share``), then a cycle starts on the rounds completed since, unless one is
        still in flight."""
        rev = library.git_rev(self.root)
        await self.landed(ep)
        await self.share(rev)
        if self.task is None and not self.orch.budget_reached() and (rounds := self.pending()):
            self.task = asyncio.create_task(self.cycle(rounds))

    async def landed(self, ep):
        """The cycle in flight, if it finished (not cancelled: Ctrl-C), lands at ``ep`` (``land``); the run's
        ``finally`` calls this too, so an accepted change is not lost when the run is cut short."""
        if self.task and self.task.done():
            task, self.task = self.task, None
            if not task.cancelled():
                await self.land(task.result(), ep)

    async def drain(self):
        """The run ends: the cycle in flight finishes (its review too) and lands now, in the run's last commit (a
        fleet's: merged into main too)."""
        if not self.task:
            return
        print("  [writer] the run ends: waiting for the cycle in flight")
        rev = library.git_rev(self.root)
        await asyncio.wait([self.task])
        await self.landed("the run's end")
        await self.share(rev)

    async def finish(self):
        """Handle the final completed episodes even when no next episode will start."""
        await self.drain()
        if not self.orch.halt and not self.orch.budget_reached() and (rounds := self.pending()):
            self.task = asyncio.create_task(self.cycle(rounds))
            await self.drain()

    async def share(self, rev):
        """A fleet's: what landed since ``rev`` goes into main now (fleet.merge), for the other robots' next
        episodes -- the library does not change during an episode, its end's merge has nothing more of it."""
        if self.orch.fleet and library.git_rev(self.root) != rev:
            print(f"  [fleet] merge with main: {await fleet.merge(self.root, self.orch.config['tools_python'])}")

    def refresh(self):
        """Prepare a fresh library copy and a private prefix for temporary packages."""
        live = library.contents(self.root)
        if self.work.exists():
            shutil.rmtree(self.work)
        library.put(self.work, live)
        for name in ("tools", library.SKILLS):
            (self.work / name).mkdir(parents=True, exist_ok=True)
        self.link()
        (self.work / library.PACKAGES).mkdir()
        (self.work / library.PACKAGES / library.PINNED).write_text(pinned(self.orch.config["tools_python"]))
        self.review.mkdir(parents=True, exist_ok=True)
        return live

    async def registration_error(self):
        """Validate with the operator's interpreter, excluding the writer's temporary installs."""
        return await asyncio.to_thread(library.registration_error, self.work, self.orch.config["tools_python"])

    def link(self):
        """The copy's tools/_common.py: a link to the repo's, whatever the writer made of it (the check runs the real
        one; it is never merged)."""
        common = self.work / "tools/_common.py"
        if common.is_dir() and not common.is_symlink():
            shutil.rmtree(common)
        else:
            common.unlink(missing_ok=True)
        common.symlink_to(library.COMMON)

    def usage(self):
        """S1's tool use over the run's rounds (history ``s1_tools``, ``s1_queued``) and the tools in tools/ it never
        used."""
        entries = [e for e in library.history(self.root) if "s1_tools" in e]
        calls, queued = Counter(), Counter()
        for e in entries:
            calls.update(e["s1_tools"])
            queued.update(e.get("s1_queued") or {})
        tools = library.files(self.root / "tools")
        unused = sorted({library.tool_of(p, tools) for p in tools} - {None} - set(calls) - set(queued))
        listed = lambda c: ", ".join(f"{k} {v}" for k, v in c.most_common()) or "none"         # noqa: E731
        return (f"S1's tool use over {len(entries)} rounds: calls {listed(calls)}; actions run through the queue "
                f"{listed(queued)} (Python S1 ran in Bash is not counted)."
                + (f" Tools in tools/ it never used: {', '.join(unused)}." if unused else ""))

    def trace(self, entry):
        """Round ``entry`` (history)'s traces, each with the task and the outcome on top: logs/<round>/s1_trace.md
        (S1's, with its work stats) and s2_trace.md (A's and B's, with B's summary).  -> their paths."""
        d = self.root / "logs" / entry["episode"]
        phases = json.loads((d / "phases.json").read_text()) if (d / "phases.json").exists() else []
        judged, stopped = library.verdict(entry), entry.get("halt") or entry.get("stop")
        solved = next((p.get("summary") for p in phases if (p.get("phase"), p.get("role")) == ("solve", "B.s2")), None)
        rec = recommend.summary(d)                           # named cards / tools S1 did not use: the writer's cue
        heads = {S1_TRACE: ("S1's trace", stats(phases, profile.episode(d, self.orch.robot))
                            + (f"\n{recommend.report(rec)}." if rec else ""), (S1,)),
                 S2_TRACE: ("A's and B's trace", f"B's summary of its solve phase: {solved}", S2)}
        for name, (title, line, roles) in heads.items():
            (d / name).write_text("\n".join([
                f"# {title}: round {entry['episode']}", f"Task of the round: {entry.get('task')}",
                f"Outcome: build {entry.get('build')}, solve {entry.get('solve')}, judge {entry.get('judge')}"
                + (f", verdict {judged}: {entry.get('judge_summary')}" if judged else "")
                + (f"; stopped: {stopped}" if stopped else ""), line,
                f"Times: seconds from the first record. Pictures: paths under {d}/ (Read one to see it).", "",
                trace(d, self.orch.robot, roles), ""]))
        return [d / name for name in heads]

    def prompt(self, lane, name, **values):
        """Read the active human decisions afresh for each writer and reviewer turn."""
        return "\n\n".join(filter(None, (lane.prompt(name, **values), decisions.message(decisions.load(self.root)))))

    async def cycle(self, rounds):
        """One writer cycle on ``rounds`` (history entries) and, when it changed something, the check and the review.
        Never raises: a failure is its outcome.  -> the outcome (``land`` applies it and records it)."""
        names, n = [e["episode"] for e in rounds], self.state["cycles"] + 1
        d = self.root / "logs" / names[-1]
        out, lane = {"cycle": n, "rounds": names, "dir": d, "result": "error"}, None
        try:
            lane = self.orch.lane(d, self.work, self.review)
            async with egress.serve(lambda line: lane.logger.message(WRITER, {"egress_refused": line})) as sock:
                lane.gate.egress = sock                      # the writer's Bash: the public web (hooks.Gate)
                traces = await asyncio.to_thread(lambda: [self.trace(e) for e in rounds])    # off the episode's loop
                listed = "\n".join(
                    f"- {e['episode']}: " + (f"verdict {library.verdict(e)}" if library.verdict(e) else
                                             f"build {e.get('build')}, solve {e.get('solve')}, judge {e.get('judge')}")
                    + f"; {e.get('s1_tool_calls')} S1 tool calls; traces {', '.join(map(str, paths))}"
                    for e, paths in zip(rounds, traces))
                before = await asyncio.to_thread(self.refresh)
                await self.compact(lane)
                out["conflicts"] = [str(c) for c in sorted((self.dir / "conflicts").glob("*.patch"))]
                feedback = "\n".join([self.state["feedback"], *(CONFLICT.format(c) for c in out["conflicts"])]).strip()
                write = await lane.run_phase(WRITE, WRITER, self.prompt(lane,
                    "write", cycle=n, rounds=listed, usage=self.usage(),
                    feedback=f"Feedback on your last cycle:\n{feedback}\n\n" if feedback else ""),
                    resume=lane.resume_id(WRITER))
                self.ran(WRITER)
                out.update(await self.gate(lane, out, before, write, listed))
        except Exception as error:                            # noqa: BLE001 -- ours, not the writer's: no retry
            out["reasons"] = [f"{type(error).__name__}: {error}"]
            print(f"  [writer] cycle {n} ERROR in the orchestrator's code (its rounds are dropped):\n"
                  + traceback.format_exc())
        if lane:
            self.orch.add_cost(lane.spent)
            if lane.held() and not self.orch.held():         # an account hold stops the whole run
                self.orch.halt = lane.halt
        shown = "accepted by the reviewer, lands at the next episode's start" if out["result"] == "accepted" else \
            out["result"]                                     # what landing makes of it: land
        print(f"  [writer] cycle {n} ({', '.join(names)}): {shown}" + "".join(
            f", {k} {', '.join(out[k])}" for k, _, _ in HOLD.values() if out.get(k)))
        return out

    def ran(self, role):
        """``role`` had a phase since its last compaction (``compact``)."""
        self.state["ran"] = sorted({*self.state.get("ran", ()), role})

    async def compact(self, lane):
        """``/compact`` the writer's and the reviewer's sessions once ``COMPACT_EVERY`` rounds were covered since the
        last time (Orchestrator.compact, as for the other roles) -- each only if it ran since (an idle reviewer: no
        call); one that failed is tried again next cycle."""
        ran = self.state.setdefault("ran", [])
        if not COMPACT_EVERY or self.state["since_compact"] < COMPACT_EVERY:
            return
        for role in [r for r in (WRITER, REVIEWER) if r in ran]:
            if record := await lane.compact(role):
                lane.log_compacted([record])
            if not record or record["status"] == "ok":
                ran.remove(role)
        if not ran:
            self.state["since_compact"] = 0
        self.save()

    async def gate(self, lane, out, before, write, rounds):
        """The writer's change (its copy against ``before``): a write phase that did not end ok -> failed (whatever the
        copy holds); none -> unchanged; else what no review may let through (``refused``), then tool registration, then
        the reviewer's verdict on it (``rounds``: the rounds it is based on, with their traces) and what it defers
        (``defer``).  -> the outcome's fields."""
        for card in (self.work / library.SKILLS / CARDS).glob("*.md"):     # Written empty: deleted (hooks.Gate)
            if card.is_file() and not card.is_symlink() and not card.read_text(errors="replace").strip():
                card.unlink()
        delta = library.changes(before, library.contents(self.work))
        fields = {"write": write["status"], "summary": write.get("summary")}
        if write["status"] != "ok":
            return {**fields, "result": "failed", "reasons": [
                f"your write phase ended {write['status']}: {write.get('error') or 'without phase_done ok'}"]}
        reasons = refused(delta)
        if delta and not reasons and (rules := decisions.load(self.root)):
            # Filter the copy before checking and reviewing it. Keep the original attempt out of redo feedback.
            kept, info, _ = merge({"before": before, "delta": delta}, before, rules)
            if info["blocked"]:
                after = {**before, **kept}
                restore = {p: after.get(p) for p in delta if delta[p] != after.get(p)}
                fields.update(blocked=info["blocked"], blocked_patch="writer.blocked.patch")
                (out["dir"] / fields["blocked_patch"]).write_text(library.patch(
                    after, {p: delta[p] for p in restore}))
                library.put(self.work, restore)
                delta = kept
        if not delta:
            return {**fields, "result": "unchanged"}
        (out["dir"] / PATCH).write_text(library.patch(before, delta))
        fields.update(delta=delta, before=before, patch=PATCH)
        out["patch"] = PATCH                                  # kept should the rest raise
        if reasons:
            return {**fields, "result": "rejected", "reasons": reasons}
        self.link()
        fields["check"] = "unchanged"
        if library.tool_code_changed(delta):
            if error := await self.registration_error():
                return {**fields, "check": "failed", "result": "rejected",
                        "reasons": [f"tool registration failed:\n{error[-2000:]}"]}
            fields["check"] = "passed"
        review = await lane.run_phase(REVIEW, REVIEWER, self.prompt(lane,
            "review", cycle=out["cycle"], rounds=rounds, patch=out["dir"] / PATCH, work=self.work,
            check=fields["check"],
            summary=write.get("summary") or "(none)"), resume=lane.resume_id(REVIEWER))
        self.ran(REVIEWER)
        verdict = review.get("result") or {}
        findings = verdict.get("findings") or []
        if review["status"] == "ok" and review["verdict"] == "accept":
            fields.update(result="accepted", verdict="accept", notes=findings)
            return await self.hold(out["dir"], fields, {k: verdict.get(k) or [] for k in HOLD})
        return {**fields, "result": "rejected", "verdict": review["verdict"], "reasons": findings or [
            f"the review did not accept it: {review.get('summary') or review.get('error') or 'no verdict'}"]}

    async def hold(self, d, fields, lists):
        """An accepted change (``fields``) without the parts the reviewer rejects or defers (``lists``: {"reject":
        files, "defer": files}; a part in both: rejected; the parts: ``part``).  A listed path may be a/, b/,
        ./-prefixed, the copy's absolute path or a directory.  In the copy a held file goes back to the live
        library's (a new one: not added), a held tool's subsection too, and the rest is merged -- unless the change is
        held whole, nothing merged, its rounds covered (rejected when a rejected part is in it, else deferred): a
        listed path that names no file of the change (fail closed: that list's outcome, ``unmatched``), every part held
        (only whitespace left), a kept file that names a tool or a picture the change adds and holds, or the rest
        failing tool registration (run only when a held file is code under tools/: not tools.md).
        The held parts: one diff per list against what is merged (``HOLD``).  -> the outcome's fields."""
        before, delta = fields["before"], fields["delta"]
        tools = {p[6:] for p in {*before, *delta} if p.startswith("tools/")}         # what tool_of asks about
        unit = lambda p: part(p, tools)                                               # noqa: E731
        held, unmatched = {}, []
        for kind in ("defer", "reject"):                                   # reject last: it wins
            for path in lists[kind]:
                p = Path(path).relative_to(self.work).as_posix() if Path(path).is_relative_to(self.work) else path
                p = re.sub(r"^(?:\./|[ab]/)+", "", p).rstrip("/")
                found = [f for f in delta if f == p or f.startswith(f"{p}/")]
                held.update((unit(f), kind) for f in found)
                unmatched += [] if found else [(kind, path)]
        kinds = {f: held[unit(f)] for f in delta if unit(f) in held}      # each held file: its list
        for kind, (key, _, _) in HOLD.items():
            fields[key] = sorted(f for f, k in kinds.items() if k == kind)
        if not held and not unmatched:
            return fields
        names = {kind: {pt[1] for pt, k in held.items() if k == kind and isinstance(pt, tuple)} for kind in HOLD}
        library.put(self.work, {p: before.get(p) for p in kinds})
        doc, live = self.work / "tools/tools.md", before.get("tools/tools.md")
        if doc.is_file() and (gone := names["reject"] | names["defer"]):
            doc.write_text(held_back(doc.read_text(), live[2].decode() if live else "", gone))
        kept = library.contents(self.work)
        rest = {p: x for p, x in library.changes(before, kept).items() if not (       # whitespace in a .md: no change
            p.endswith(".md") and x and before.get(p) and x[0] == before[p][0] == "file"
            and x[2].split() == before[p][2].split())}
        images = [f for f in kinds if f.startswith(f"{library.SKILLS}/images/")]
        new = dangling(names["reject"] | names["defer"], images, before)
        names_held = [f"{p} names {n}" for p, x in rest.items() if x and x[0] == "file" and p != DOC
                      and p.endswith((".py", ".md")) for n in named(x[2].decode(errors="replace"), new)]
        error = None
        if not unmatched and not names_held and library.tool_code_changed(kinds) and library.tool_code_changed(rest):
            error = await self.registration_error()
        why = (f"the reviewer named {', '.join(p for _, p in unmatched)}, which the change does not have" if unmatched
               else "every part of it is held back" if not rest
               else f"what remains uses what is held back: {'; '.join(names_held)}" if names_held
               else f"what remains fails tool registration:\n{error[-2000:]}" if error else None)
        if why:
            whole = "reject" in kinds.values() or any(k == "reject" for k, _ in unmatched)
            return {**fields, "result": "rejected" if whole else "deferred", "reasons": [why],
                    **({"unmatched": [p for _, p in unmatched]} if unmatched else {})}
        full = {p: x for p, x in {**before, **delta}.items() if x is not None}
        for kind, (key, name, _) in HOLD.items():                         # the held parts as the writer made them
            if fields[key]:
                after = {p: x for p, x in {**kept, **{f: full.get(f) for f in fields[key]}}.items() if x is not None}
                if names[kind] and "tools/tools.md" in after and "tools/tools.md" in full:
                    md = after["tools/tools.md"]
                    after["tools/tools.md"] = (*md[:2], held_back(md[2].decode(), full["tools/tools.md"][2].decode(),
                                                                  names[kind]).encode())
                (d / name).write_text(library.patch(kept, library.changes(kept, after)))
                fields[f"{key}_patch"] = name
        return {**fields, "delta": rest}

    def check_landing(self, live, land):
        """Register the exact tool set that would be published using the operator's environment."""
        with tempfile.TemporaryDirectory(prefix="coevolve-landing-") as tmp:
            library.put(tmp, {p: x for p, x in {**live, **land}.items() if p.startswith("tools/") and x})
            return library.registration_error(tmp, self.orch.config["tools_python"])

    async def put_in(self, out, ep):
        """Reconcile an accepted change with concurrent edits and commit only reviewed library files."""
        n = out["cycle"]
        while True:
            library.require_clean(self.root)
            live, rules = library.contents(self.root), decisions.load(self.root)
            land, info, side = merge(out, live, rules)
            mixed, held = info["merged_with_live"], info["held_conflicts"]
            if not land and info["blocked"] and not held:
                return {**out, **info, "result": "unchanged"}
            why = "every part of it conflicts with changes the live library got since your copy (another robot's)" \
                if held and not land else None
            if not why and library.tool_code_changed(land):
                error = await asyncio.to_thread(self.check_landing, live, land)
                if error:
                    why = f"the final tool catalog failed registration:\n{error[-2000:]}"
                # An operator may have edited the library or registered a decision during validation.
                library.require_clean(self.root)
                if rules != decisions.load(self.root) or live != library.contents(self.root):
                    continue
            break
        out = {**out, **info}
        if why:
            print(f"  [writer] cycle {n} NOT landed at {ep}: {why.splitlines()[0]}")
            return {**out, "result": "rejected", "reasons": [f"accepted, but {why}"]}
        try:
            library.put(self.root, land)
            rev = library.commit(self.root, land, f"{out['rounds'][-1]}: writer cycle {n} accepted, "
                                 f"merged at {ep} code={library.code_rev()}" + (" (conflicts held)" if held else ""))
        except Exception as error:                           # noqa: BLE001 -- ours: the episodes go on
            library.put(self.root, {p: live.get(p) for p in land})   # nothing half merged
            print(f"  [writer] cycle {n} ERROR merging it, the live library put back:\n" + traceback.format_exc())
            return {**out, "result": "error", "reasons": [f"merging it: {type(error).__name__}: {error}"]}
        if held:
            patch = self.dir / "conflicts" / f"{time.strftime('%Y%m%d-%H%M%S')}-cycle{n}.patch"
            patch.parent.mkdir(parents=True, exist_ok=True)
            patch.write_text(side)
            out["conflict_patch"] = str(patch)
        print(f"  [writer] cycle {n} landed at {ep}: merged into {self.root} ({rev})"
              + (f"; merged with the live library's changes: {', '.join(mixed)}" if mixed else "")
              + (f"; held as conflicts: {', '.join(held)} ({out['conflict_patch']})" if held else ""))
        return {**out, "merged": ep}

    async def land(self, out, ep):
        """A finished cycle's outcome, at ``ep``'s start (or the run's end), recorded in its writer.json: an accepted
        change goes into the live library, merged with what changed there since its copy (``put_in``; S1 is told of
        what merged: library.s1_news).  The writer's next cycle gets the feedback on this one (only).  The
        first failed write can be retried. A fleet conflict stays until a cycle handles it."""
        patch = out["dir"] / PATCH
        if out["result"] == "accepted":
            out = await self.put_in(out, ep)
        result, n = out["result"], out["cycle"]
        rounds = f"cycle {n} (rounds {', '.join(out['rounds'])})"
        notes = "".join(f"\n- {x}" for x in out.get("notes") or ())
        reasons = "".join(f"\n- {x}" for x in out.get("reasons") or ())
        failures = self.state.get("failures", 0) + 1 if result == "failed" else 0
        again = 0 < failures < FAILURES
        unreviewed = (f" Your change, not reviewed, as a diff: {patch}: redo what of it is worth having."
                      if out.get("patch") else "")
        held = "".join(f"\nThe reviewer's {key} parts ({why}): {', '.join(out[key])}" + (
            f"; as a diff: {out['dir'] / out[key + '_patch']}" if out.get(f"{key}_patch") else "") + "."
            for key, _, why in HOLD.values() if out.get(key))
        notes = f"\nThe reviewer's notes (fix what is worth fixing):{notes}" if notes else ""
        merging = "" if result != "accepted" or not (out.get("merged_with_live") or out.get("held_conflicts")) else \
            "".join(f"\n{label}: {', '.join(paths)}." for label, paths in (
                ("Merged as you made it", [p for p in out["landed"] if p not in out["merged_with_live"]]),
                ("Merged line by line with changes the live library got since your copy (another robot's: a fleet "
                 "sync)", out["merged_with_live"])) if paths) + (
            "\nHeld back, conflicting with changes the live library got since your copy (its version kept): "
            + ", ".join(out["held_conflicts"]) + f"; your side as a diff: {out['conflict_patch']}: redo it on the "
            "current version." if out["held_conflicts"] else "")
        self.state["feedback"] = (                     # the reviewer's slip, not the change's
            f"Your change of {rounds} was not merged: the reviewer listed {', '.join(out['unmatched'])}, which matched "
            f"nothing in the change, so nothing was merged. You may resubmit the change unchanged (as a diff: {patch})."
            + held + notes) if out.get("unmatched") else {
            "accepted": f"Your change of {rounds} was accepted and merged into the live library at {ep}" + (
                        ", without the parts held back." if held or "Held back" in merging else ".") + held + merging
                        + notes,
            "deferred": f"Your change of {rounds} was DEFERRED as a whole ({HOLD['defer'][2]}); nothing was merged:"
                        f"{reasons}\nThe change as a diff: {patch}." + held + notes,
            "rejected": f"Your change of {rounds} was REJECTED and discarded:{reasons}\nThe rejected change as a "
                        f"diff: {patch}. You may redo it properly; the redo is reviewed again." + held + notes,
            "failed": f"Your {rounds} failed, nothing was merged, and your copy starts over from the live library:"
                      f"{reasons}" + ("" if again else "\nIts rounds are dropped after that many failures in a row."),
            "error": f"Your {rounds} stopped on an error of the orchestrator, not of your work:{reasons}\nNothing was "
                     "merged." + unreviewed,
        }.get(result, "")
        # A decision can arrive during review or a landing check. Never suggest redoing a superseded draft.
        if result not in ("accepted", "unchanged") and out.get("delta") and (rules := decisions.load(self.root)):
            live = library.contents(self.root)
            obsolete = decisions.blocked(rules, live, out["delta"]) | {
                p for p in out["delta"] if decisions.stale(rules, p, out["before"].get(p), live.get(p))}
            if obsolete:
                out["blocked"] = sorted(obsolete.union(out.get("blocked", ())))
                self.state["feedback"] = "An operator decision superseded your draft. Start from the current library."
        if failures >= FAILURES:
            print(f"  [writer] cycle {n}: the write phase failed {failures} times in a row: rounds "
                  f"{', '.join(out['rounds'])} DROPPED")
        self.state.update(cycles=n, failures=0 if failures >= FAILURES else failures,
                          since_compact=self.state["since_compact"] + len(out["rounds"]),
                          **({} if again else {"covered": out["rounds"][-1]}))
        for conflict in map(Path, out.get("conflicts") or ()):    # handled: kept with its rounds
            if result in ("accepted", "unchanged") and conflict.exists():
                conflict.rename(out["dir"] / conflict.name)
        self.save()
        record = {k: v for k, v in out.items() if k not in ("dir", "delta", "before")}
        (out["dir"] / RESULT).write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
