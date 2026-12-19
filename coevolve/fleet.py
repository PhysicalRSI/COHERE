"""Fleet experiments (coevolve/README.md): several robots evolve in parallel, each with its own trio of agents in its
own git worktree runs/<fleet>/robots/<robot> (branch <robot>), and share one copy of skills/ and tools/ --
the fleet repo's branch main, checked out in runs/<fleet> itself.  Each robot brings its branch up to main when an
episode starts (``sync``) and merges main in -- right after its writer's change landed (writer.py) and when the
episode ends -- (``merge``, one robot at a time under the fleet's lock); a conflict in the library goes to the
robot's writer."""
from __future__ import annotations

import asyncio
import contextlib
import fcntl
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from . import decisions, library

ROBOT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
# The library (library.contents), as path prefixes: its writer redoes a conflict there
WRITERS = ("tools/", "skills/s1_skills/", "skills/s2_skill.md", "skills/images/s1_", "skills/images/s2_")


class MergeError(Exception):
    pass


def robots(fleet):
    return sorted(library.subdirs(Path(fleet) / "robots"))


def validate_names(names):
    """Robot IDs become both Git branches and directory names."""
    if not names or len(set(names)) != len(names):
        raise SystemExit("supply one or more distinct robot IDs")
    for name in names:
        if not ROBOT_ID.fullmatch(name) or name in ("main", "HEAD") or ".." in name or name.endswith((".", ".lock")):
            raise SystemExit(f"invalid robot ID for a fleet: {name!r}")


def new(note="", names=(), src=None):
    """Create a shared main branch and one Git worktree per robot."""
    validate_names(names)
    dest = library.RUNS / library.new_name("fleet", note)
    library.create_root(dest, library.experiment(src) if src else None, robots=names)
    for robot in names:
        library.git(dest, "worktree", "add", "-q", "-b", robot, f"robots/{robot}", "main", check=True)
    return dest


def git(root, *args):
    out = library.git(root, *args)
    if out.returncode:
        raise MergeError(f"git {' '.join(args)}: {(out.stderr or out.stdout).strip()[-500:]}")
    return out.stdout


@contextlib.asynccontextmanager
async def lock(fleet):
    """The fleet-wide merge lock (fcntl.flock on runs/<fleet>/.merge.lock): robots merge one at a time."""
    with open(Path(fleet) / ".merge.lock", "a") as f:
        await asyncio.to_thread(fcntl.flock, f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


async def sync(root, python):
    """Update a clean worker. A branch with local commits must pass the normal sharing checks."""
    library.require_clean(root)
    if git(root, "rev-list", "-1", "main..HEAD"):
        return await merge(root, python)
    before = library.git_rev(root)
    git(root, "merge", "--ff-only", "-q", "main")
    after = library.git_rev(root)
    return "up to date" if after == before else f"fast-forwarded {before}..{after}"


async def merge(root, python):
    """Resolve divergent changes, validate the combined catalog, then fast-forward main under the lock."""
    root = Path(root)
    fleet, branch = library.fleet_of(root), root.name
    async with lock(fleet):
        library.require_clean(root)
        library.require_clean(fleet)
        rules = decisions.load(fleet)
        out = library.git(root, "merge", "--no-edit", "--no-commit", "-q", "main")
        notes, paths = [], []
        try:
            if out.returncode:
                paths = [p for p in git(root, "diff", "--name-only", "-z", "--diff-filter=U").split("\0") if p]
                if not paths:
                    raise MergeError(f"git merge main: {(out.stderr or out.stdout).strip()[-500:]}")
            blocked = resolve_conflicts(root, paths, notes, rules)
            merging = library.git(root, "rev-parse", "-q", "--verify", "MERGE_HEAD").returncode == 0
            if blocked and not merging:
                git(root, "commit", "-qm", "Apply operator decisions before sharing the library")
            # Independently valid branches can combine into an invalid catalog without any Git conflict.
            changed = git(root, "diff", "--cached", "--name-only", "--no-renames", "-z", "main", "--", "tools")
            if library.tool_code_changed(changed.split("\0")):
                error = await asyncio.to_thread(library.registration_error, root, python)
                if error:
                    raise MergeError(f"combined tool registration failed:\n{error}")
            if merging:
                git(root, "commit", "--no-edit", "-q")
        except MergeError:
            library.git(root, "merge", "--abort")
            raise
        library.require_clean(root)
        library.require_clean(fleet)
        git(fleet, "merge", "--ff-only", "-q", branch)
        return "merged" + (f" ({'; '.join(notes)})" if notes else "")


def resolve_conflicts(root, paths, notes, rules):
    mains, sides, skip = [], {}, set()                          # superseded changes never go to the writer
    for path in paths:
        if (merged := merge_doc(root, path, rules, skip)) is not None:
            (Path(root) / path).write_bytes(merged[0])
            git(root, "add", "--", path)
            notes.append(f"{path} merged" + (f", main's version of {', '.join(merged[1])}" if merged[1] else ""))
            sides[path] = merged[2]
            continue
        if library.git(root, "cat-file", "-e", f"main:{path}").returncode == 0:
            git(root, "checkout", "main", "--", path)
        else:
            git(root, "rm", "-q", "--", path)
        mains.append(path)
    if mains:
        notes.append(f"main's version of {', '.join(mains)}")
    blocked = apply_decisions(root, rules) if rules else set()
    skip.update(blocked)
    if skip:
        notes.append("operator decisions: " + ", ".join(sorted(skip)))
    lost = [p for p in mains if p.startswith(WRITERS) and p not in skip]
    mine = "".join(sides.values()) + (
        git(root, "diff", "--binary", "main...HEAD", "--", *lost) if lost else "")
    if mine:                                                     # resolved: the writer's (writer.py)
        patch = Path(root) / library.WRITER_DIR / "conflicts" / f"{time.strftime('%Y%m%d-%H%M%S')}-{root.name}.patch"
        patch.parent.mkdir(parents=True, exist_ok=True)
        patch.write_text(mine)
        notes.append(f"this robot's change of the library for its writer: {patch.name}")
    return blocked


def apply_decisions(root, rules):
    """Apply the writer's filter to the actual changes against main, including clean merges and fast-forwards."""
    from .writer import merge as merge_library
    paths = git(root, "diff", "--cached", "--name-only", "--no-renames", "-z", "main", "--", *library.EVOLVABLE)
    if not paths:
        return set()
    files = paths.rstrip("\0").split("\0")
    live, candidate = ({p: x for p in files if (x := decisions.entry(root, rev, p)) is not None}
                       for rev in ("main", git(root, "write-tree").strip()))
    delta = library.changes(live, candidate)
    # The writer checks references against the full library. Only changed paths need exact main/index blobs.
    live.update({p: x for p, x in library.contents(library.fleet_of(root)).items() if p not in delta})
    kept, info, _ = merge_library(dict(before=live, delta=delta), live, rules)
    restore = {p.partition("#")[0] for p in info["blocked"]}
    if restore:
        if git(root, "diff", "--name-only", "--", *restore):
            raise MergeError("unstaged changes to operator-protected files")
        library.put(root, {p: kept.get(p, live.get(p)) for p in restore})
        git(root, "add", "-A", "--", *restore)
    return restore


def merge_doc(root, path, rules, skip):
    """A conflicting tools/tools.md or skills/s2_skill.md merged from the merge's stages (base, this robot's, main's)
    as a writer's landing merges it (writer.py): tools.md section by section (``split_doc``: Part 2 one per tool, so
    entries of different tools never conflict; a section both changed keeps main's), s2_skill.md as a union of both
    sides' lines. A conflict with a registered deletion takes main's lines instead, including on S1 cards.
    -> (the merged bytes, the sections that kept main's, this robot's side of those as a diff), or None: another
    path or a side without it."""
    from .writer import DOC, S2_DOC, merge as merge_library              # writer imports this module
    if path not in (DOC, S2_DOC) and not (rules and path.startswith(WRITERS)):
        return None
    stages = [subprocess.run(["git", "-C", str(root), "show", f":{n}:{path}"], capture_output=True) for n in (1, 2, 3)]
    base, ours, live = ({path: ("file", 0o644, s.stdout)} if s.returncode == 0 else {} for s in stages)
    stale = rules and decisions.stale(rules, path, base.get(path), live.get(path))
    if not ours or not live or (path not in (DOC, S2_DOC) and not (stale and path.endswith(".md"))):
        if stale or (rules and decisions.blocked(rules, live, library.changes(live, ours))):
            skip.add(path)
        return None
    land, info, side = merge_library(dict(before=base, delta=library.changes(base, ours)), live, rules, full=False)
    if info["blocked"] or info["kept_live"]:
        skip.add(path)
    return land.get(path, live[path])[2], info["held_conflicts"], side


# -- running ------------------------------------------------------------------------------------------------------
FORWARD = ("config", "system2", "system1", "backend", "a_backend", "b_backend", "s1_backend", "writer_backend",
           "reviewer_backend", "recommender_backend", "codex_model", "episodes")


def forward(args):
    """fleet run's model / backend / config / episodes flags, for every robot's run (the config file as an absolute
    path; --tasks and --yes: ``launch``'s)."""
    out = []
    for key in FORWARD:
        value = getattr(args, key, None)
        if value or (key == "episodes" and value is not None):
            out += [f"--{key.replace('_', '-')}", str(Path(value).resolve()) if key == "config" else str(value)]
    return out


def launch(fleet, names, *, tasks, yes=False, extra=()):
    """Check all tasks and live sessions before starting any robot process."""
    from tools import _common
    from .orchestrator import read_tasks
    validate_names(names)
    library.require_clean(fleet)
    for name in names:
        read_tasks(tasks, name)
        library.require_clean(fleet / "robots" / name)
    missing = [r for r in names if not _common.daemon_alive(_common.read_state(r))]
    if missing:
        raise SystemExit("no live session daemon for " + ", ".join(missing) + ". Start one first (or leave them out "
                         "with --robots):\n" + "\n".join(f"  python3 -m robot session start {r} \"coevolve\""
                                                         for r in missing))
    if not yes:
        input(f"start {len(names)} orchestrator processes ({', '.join(names)}) on {fleet.name}? Enter / Ctrl-C ")
    out_dir = library.runtime() / "coevolve"
    out_dir.mkdir(parents=True, exist_ok=True)
    pids = {}
    for robot in names:
        out = out_dir / f"{fleet.name}-{robot}.out"
        with open(out, "a") as f:
            proc = subprocess.Popen([sys.executable, "-u", "-m", "coevolve", "run", "--root", str(fleet / "robots" / robot),
                                     "--robot", robot, "--yes", "--tasks", str(tasks), *extra],
                                    cwd=library.REPO, stdin=subprocess.DEVNULL,
                                    stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                                    preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
        pids[robot] = proc.pid
        print(f"{robot}: pid {proc.pid}, output {out}")
    return pids


def stats(fleet):
    return "\n\n".join(f"== {robot}\n{library.stats(fleet / 'robots' / robot)}" for robot in robots(fleet))
