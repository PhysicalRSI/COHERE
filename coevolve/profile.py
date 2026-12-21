"""Where S1's time went (``python -m coevolve profile --exp <exp> [--robot R] [--episode E] [--phase P]``).

Per episode (summed per robot and per experiment), over the robot phases (build / solve / judge, or ``--phase``):

* ``wall``: the phases' wall time (phases.json);
* ``busy``: S1 working on goals -- from an s2's goal (``[goal]``) to its close (``goal_closed``: done, stop, error);
* ``model``: S1's turns minus its own tool executions (tool_use -> PostToolUse), inside ``busy``;
* ``moving``: the arms executing an action, either arm (the union of the skill runs in ``.runtime/tool_runs``:
  each row that submitted an action ran over ``[time - duration_s, time]``), inside ``busy``;
* ``mov&model``: motion while S1's model runs (pipelining);
* ``idle``: the KPI, the share of ``busy`` with no arm moving; ``gap``: median / mean model interval between two tool
  calls (the time S1 thinks between steps).

``episode()`` also gives S1's work per goal ("instructions"), tool calls, queued actions and error codes: the
writer's traces (writer.py) and history fields.

Queued action counts are derived from completion reports.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import statistics
import time

from . import library
from .hooks import S1, TOOLS_MCP

ROBOT_PHASES = ("build", "solve", "judge")


# -- interval sets: sorted lists of disjoint [a, b] ------------------------------------------------------------
def merge(intervals):
    out = []
    for a, b in sorted((a, b) for a, b in intervals if b > a):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def total(intervals):
    return sum(b - a for a, b in intervals)


def intersect(x, y):
    x, y, out, i, j = merge(x), merge(y), [], 0, 0
    while i < len(x) and j < len(y):
        a, b = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if b > a:
            out.append([a, b])
        i, j = (i + 1, j) if x[i][1] < y[j][1] else (i, j + 1)
    return out


def subtract(x, y):
    out = []
    for a, b in merge(x):
        for c, d in merge(y):
            if d <= a or c >= b:
                continue
            if c > a:
                out.append([a, c])
            a = max(a, d)
        if b > a:
            out.append([a, b])
    return out


# -- arm motion from the skill-run log ---------------------------------------------------------------------------
_ROWS = {}


def _rows(path):
    """(time, duration_s, robot) of the rows of one tool_runs file that submitted an action (cached by mtime)."""
    key = (path, path.stat().st_mtime, path.stat().st_size)
    if key not in _ROWS:
        rows = []
        for line in path.read_text(errors="replace").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("action") is not None and not r.get("dry_run") and r.get("duration_s"):
                rows.append((float(r["time"]), float(r["duration_s"]), r.get("robot")))
        _ROWS[key] = rows
    return _ROWS[key]


def motions(robot, t0, t1, runtime=None):
    """Merged intervals in [t0, t1] during which ``robot`` executed a skill's action (either arm)."""
    base, out = Path(runtime or library.runtime()) / "tool_runs", []
    days = sorted({time.strftime("%Y%m%d", time.localtime(t)) for t in range(int(t0) - 86400, int(t1) + 86400, 3600)})
    for day in days:
        path = base / f"{day}.jsonl"
        if path.exists():
            out += [[max(t0, t - d), min(t1, t)] for t, d, r in _rows(path) if r == robot and t > t0 and t - d < t1]
    return merge(out)


# -- S1's timeline from the episode logs -----------------------------------------------------------------------------
def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def timeline(d, phases=ROBOT_PHASES):
    """S1 in ``phases`` of episode dir ``d``: ``windows`` [(sender, t0, t1)] (goal -> its close), ``turns``
    and ``tools`` (interval lists), ``assistant`` (model turns), ``calls`` (its calls.jsonl rows)."""
    msgs = [m for m in read_jsonl(Path(d) / "messages.jsonl") if m.get("role") == S1 and m.get("phase") in phases]
    calls = [c for c in read_jsonl(Path(d) / "calls.jsonl") if c.get("role") == S1 and c.get("phase") in phases]
    started, windows, turns, assistant = {}, [], [], 0
    window = turn = None
    for m in msgs:
        t, msg, inbound = m["time"], m.get("msg") or {}, str(m.get("inbound", ""))
        if "goal_closed" in m:
            if window is not None:
                windows.append((window[0], window[1], t))
            window = None
            continue
        if inbound.startswith(("[goal", "[queue")):
            if inbound.startswith("[goal") and m.get("from") not in ("orchestrator", "queue"):
                window = window or (m.get("from"), t)
            turn = t if turn is None else turn
        elif msg.get("type") == "AssistantMessage":
            assistant += 1
            turn = t if turn is None else turn
            started.update({b["id"]: t for b in msg.get("content") or [] if "id" in b})
        elif msg.get("type") == "ResultMessage":
            if turn is not None:
                turns.append([turn, t])
            turn = None
    if window is not None:
        windows.append((*window, msgs[-1]["time"]))
    tools = [[started[c["tool_use_id"]], c["time"]] for c in calls if c.get("tool_use_id") in started]
    return {"windows": windows, "turns": merge(turns), "tools": merge(tools), "assistant": assistant, "calls": calls}


def episode(d, robot=None, phases=ROBOT_PHASES, runtime=None):
    """-> the profile of one episode dir (seconds), and S1's work there: ``instructions`` (each goal from the s2's
    message to its close, with the time the arms moved and the longest pause), ``turns`` (model turns),
    ``tools`` (calls per tool), ``queued`` (queued actions per tool, from their end reports in
    queue/done/) and ``errors`` (the error codes of its calls and of those reports: a motion call returns at once,
    its action fails later)."""
    d = Path(d)
    robot = robot or d.name.split("-", 2)[-1]
    tl = timeline(d, phases)
    busy = merge([[a, b] for _, a, b in tl["windows"]])
    model = intersect(subtract(tl["turns"], tl["tools"]), busy)
    moves = motions(robot, busy[0][0], busy[-1][1], runtime) if busy else []
    moving = intersect(moves, busy)
    wall = sum(p.get("duration_s") or 0 for p in json.loads((d / "phases.json").read_text())
               if p.get("phase") in phases) if (d / "phases.json").exists() else 0.0
    instructions = []
    for sender, t0, t1 in tl["windows"]:
        inside = intersect(moves, [[t0, t1]])
        edges = [t0, *(t for move in inside for t in move), t1]
        instructions.append({"from": sender, "s": t1 - t0, "moving_s": total(inside),
                             "longest_pause_s": max(edges[i + 1] - edges[i] for i in range(0, len(edges), 2))})
    errors, queued = Counter(), Counter()
    for report in sorted((d / "queue/done").glob("report-*.json")):
        try:
            report = json.loads(report.read_text())
        except (OSError, ValueError):
            continue
        errors[report.get("error_code")] += 1
        queued[report.get("name")] += 1
    errors.update(c.get("error_code") for c in tl["calls"])
    errors.pop(None, None)
    return {"episode": d.name, "robot": robot, "wall_s": wall, "busy_s": total(busy), "model_s": total(model),
            "moving_s": total(moving), "moving_model_s": total(intersect(moving, model)),
            "calls": len(tl["calls"]), "gaps": [b - a for a, b in model],
            "instructions": instructions, "turns": tl["assistant"], "tools": dict(Counter(c["tool"].replace(TOOLS_MCP, "") for c in tl["calls"]).most_common()),
            "queued": {k: v for k, v in queued.most_common() if k}, "errors": dict(errors.most_common())}


def summed(rows, name):
    keys = ("wall_s", "busy_s", "model_s", "moving_s", "moving_model_s", "calls")
    return {"episode": name, **{k: sum(r[k] for r in rows) for k in keys}, "gaps": [g for r in rows for g in r["gaps"]]}


def line(r):
    m = lambda s: f"{s / 3600:.1f}h" if s >= 7200 else f"{s / 60:.1f}m"           # noqa: E731
    idle = 1 - r["moving_s"] / r["busy_s"] if r["busy_s"] else 0.0
    gaps = r["gaps"]
    gap = f"{statistics.median(gaps):.1f}/{statistics.mean(gaps):.1f}s" if gaps else "-"
    return (f"{r['episode']:<34} {m(r['wall_s']):>7} {m(r['busy_s']):>7} {m(r['model_s']):>7} {m(r['moving_s']):>7} "
            f"{m(r['moving_model_s']):>9} {idle:>6.0%} {r['calls']:>6} {gap:>11}")


def report(exp, robot=None, episode_name=None, phases=ROBOT_PHASES):
    """The profile table of an experiment (a fleet: per robot worktree), as text."""
    root = library.experiment(exp) if not Path(exp).is_dir() else Path(exp)
    roots = [root / "robots" / r for r in sorted(library.subdirs(root / "robots"))] if (root / "robots").is_dir() \
        else [root]
    head = (f"{'episode':<34} {'wall':>7} {'busy':>7} {'model':>7} {'moving':>7} {'mov&model':>9} {'idle':>6} "
            f"{'calls':>6} {'gap med/mean':>11}")
    out, everything = [f"phases: {', '.join(phases)}", head], []
    for r in roots:
        eps = sorted(p for p in (r / "logs").glob("2*") if p.is_dir() and
                     (robot is None or p.name.endswith("-" + robot)) and
                     (episode_name is None or p.name.startswith(episode_name)))
        rows = [x for x in (episode(p, phases=phases) for p in eps) if x["busy_s"]]
        if not rows:
            continue
        out += [line(x) for x in rows]
        out.append(line(summed(rows, f"= {rows[0]['robot']} ({len(rows)} episodes)")))
        actions = sum(sum(x["queued"].values()) for x in rows)
        if actions:
            out.append(f"  queue: {actions} queued actions")
        everything += rows
    if len({x["robot"] for x in everything}) > 1:
        out.append(line(summed(everything, f"= {root.name.split('-')[0]} ({len(everything)} episodes)")))
    out.append("busy = S1 working on goals; model = its turns minus its tool calls; moving = arms executing "
               "actions (either arm); idle = busy with no arm moving; gap = model time between two tool calls")
    return "\n".join(out)
