"""Experiment roots, library snapshots, validation, rollback and version history."""
from __future__ import annotations

import ast
from collections import Counter
import difflib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import time

from tool_server import lookup

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"                     # one evolvable root per experiment
RUN_NAME = re.compile(r"(run|fleet)(\d+)-(\d{8})-(\d{4})(?:-(.+))?")    # run|fleet<N>-<YYYYMMDD>-<HHMM>[-<note>]
NOTE = re.compile(r"[\w-]+")            # letters / digits, _ and -
SKILLS = "skills"                       # <root>/skills/: s1_skills/<name>.md (S1's cards), s2_skill.md, images/
EVOLVABLE = (SKILLS, "tools")           # the role prompts are not: the orchestrator reads coevolve/prompts/coevolve/
SEED = {SKILLS: REPO / "coevolve/skills", "tools": REPO / "tools"}   # never modified
COMMON_CARD = f"{SKILLS}/s1_skills/common.md"
COMMON = REPO / "tools/_common.py"       # shared by every experiment: tools/_common.py is a symlink to it
IGNORE = shutil.ignore_patterns("__pycache__", ".scratch")      # tools/.scratch/: S1's scratch, not versioned
S1_SEEN = Path("logs/.s1_library")     # under a run's root: the library as S1's last changelog went out (s1_news)
WRITER_DIR = Path("logs/.writer")       # under a run's root: the writer's (writer.py); conflicts/: what a fleet merge
                                        # dropped of this robot's library, for its writer (fleet.resolve_conflicts)
PACKAGES = "packages"                   # temporary pip prefix in the writer's private copy
SITE = REPO / "coevolve/site"           # the writer's pip wrapper and sitecustomize.py
PINNED = "pinned.txt"                   # in the writer copy's area: the interpreter's own packages, pip's constraints
AGY_ROOT = REPO.parent / ".cohere-agy"    # One private home per experiment and role.
REGISTRATION = """
import sys
sys.path.insert(0, '.')
from tool_server.mcp_server import discover_skills
discover_skills(strict=True)
print("registered")
"""


# -- experiments -------------------------------------------------------------------------------------------------
def create_root(dest, src=None, robots=None):
    """Copy the seed or an experiment's library to a new Git repository.
    Fleet worktrees share an absolute link to the public tool runtime.
    """
    dest = Path(dest)
    if src:
        require_clean(src)
    sources = {n: Path(src) / n for n in EVOLVABLE} if src else SEED

    def ignore(directory, entries):
        skipped = IGNORE(directory, entries)
        if Path(directory) == sources["tools"]:
            skipped.add("_common.py")  # relink the shared runtime below
        return skipped

    for name, source in sources.items():
        shutil.copytree(source, dest / name, ignore=ignore)
    link = dest / "tools/_common.py"
    link.symlink_to(COMMON if robots else os.path.relpath(COMMON, link.parent))   # worktrees sit deeper: absolute
    (dest / ".gitignore").write_text(f"logs/\n__pycache__/\ntools/.scratch/\n/{PACKAGES}/\n"
                                     + ("robots/\n.merge.lock\n" if robots else ""))
    identity = [("config", k, git(REPO, "config", k).stdout.strip() or v)        # the main repo's author
                for k, v in (("user.name", "coevolve"), ("user.email", "coevolve@localhost"))]
    for args in (("init", "-q", *(("-b", "main") if robots else ())), *identity, ("add", "-A"),
                 ("commit", "-qm", f"baseline from {Path(src).name if src else 'seed'}")):
        git(dest, *args, check=True)
    (dest / "logs").mkdir()
    if src:
        from . import decisions
        decisions.inherit(src, dest)
    return dest


def subdirs(d):
    """The directories in ``d``, not the hidden ones (logs/.writer: the writer's, not an episode)."""
    return [p.name for p in Path(d).iterdir() if p.is_dir() and not p.name.startswith(".")] if Path(d).is_dir() else []


def experiment(name):
    """runs/<name> of an existing experiment (or fleet), by its full name or by ``runN`` / ``fleetN`` alone; else
    SystemExit."""
    names = subdirs(RUNS)
    found = [name] if name in names else [n for n in names if re.fullmatch(r"(run|fleet)\d+", name) and
                                          n.startswith(name + "-")]
    if len(found) != 1:
        raise SystemExit(f"no experiment {name!r} in runs/ (give its full name, runN or fleetN; create one: "
                         "python -m coevolve new [note] / fleet new [note])")
    return RUNS / found[0]


def new_name(kind, note=""):
    """runs/<kind><N>-<YYYYMMDD>-<HHMM>[-<note>] (kind run or fleet; N = 1 + the highest N of that kind) -> name."""
    note = "-".join(str(note).split())
    if note and not NOTE.fullmatch(note):
        raise SystemExit(f"bad note {note!r}: letters, digits, _ and - only")
    n = 1 + max((int(m.group(2)) for d in subdirs(RUNS) if (m := RUN_NAME.fullmatch(d)) and m.group(1) == kind),
                default=0)
    name = f"{kind}{n}-{time.strftime('%Y%m%d-%H%M')}" + (f"-{note}" if note else "")
    from .hooks import BASH_DENY, BASH_FLAGS           # S1's Bash blacklist must not fire on the experiment's own path
    if re.search(r"robot\d+", name) or any(pattern.search(name) for pattern, _ in BASH_DENY + BASH_FLAGS):
        raise SystemExit(f"bad experiment name {name!r}: S1's Bash blacklist would match it (robotN, coevolve, git, ...)")
    if (RUNS / name).exists():
        raise SystemExit(f"runs/{name} exists already")
    return name


def new_experiment(note="", src=None):
    """Create runs/run<N>-<YYYYMMDD>-<HHMM>[-<note>] (N = 1 + the highest existing N) -> its path."""
    name = new_name("run", note)
    if src and (experiment(src) / "robots").is_dir():
        raise SystemExit(f"{src} is a fleet: a single run starts from a run or the seed")
    return create_root(RUNS / name, experiment(src) if src else None)


def fleet_of(root):
    """The fleet whose robot worktree ``root`` is (runs/<fleet>/robots/<robot>), else None."""
    root = Path(root)
    return root.parent.parent if root.parent.name == "robots" and (root.parent.parent / ".git").is_dir() else None


def exp_name(root):
    """A unique directory name for an experiment or one of its robot worktrees."""
    fleet = fleet_of(root)
    return f"{fleet.name}.{Path(root).name}" if fleet else Path(root).name


def runtime():
    """The runtime directory shared with the robot code (COHERE_RUNTIME_DIR, default <repo>/.runtime)."""
    return Path(os.environ.get("COHERE_RUNTIME_DIR") or REPO / ".runtime")


# -- history ---------------------------------------------------------------------------------------------------
def history(root):
    path = Path(root) / "logs/history.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def append_history(root, entry):
    path = Path(root) / "logs/history.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def verdict(entry):
    """A's verdict on B in a history entry (or a phase record set), counted only when the judge phase ended ok: a
    judge that could not judge (status failed: e.g. TAKEN_OVER) still has to give one, which says nothing."""
    return entry.get("verdict") if entry.get("judge") == "ok" else None


def stats(root):
    entries = history(root)
    if not entries:
        return "no episodes"

    def cost(entry):
        return "unknown" if entry.get("cost") is None else f"${entry['cost']:.2f}"

    lines = [f"{e['episode']}  build={e.get('build')} solve={e.get('solve')} judge={e.get('judge')} "
             f"verdict={e.get('verdict')}  tools={e.get('tools')}  cost={cost(e)}  "
             f"lib={e.get('library_rev')}  {' '.join((e.get('task') or '').split())[:60]}" for e in entries]
    built = sum(e.get("build") == "ok" for e in entries)
    judged = [v for e in entries if (v := verdict(e))]
    unjudged = sum(e.get("judge") not in (None, "ok") for e in entries)    # the judge phase ran, did not end ok
    verdicts = (f"{judged.count('success')}/{len(judged)} judged a success (A's verdict), {unjudged} not judged"
                if any(e.get("verdict") for e in entries) else "no verdicts recorded")
    lines.append(f"\n{len(entries)} episodes, {built} built, {sum(e.get('solve') == 'ok' for e in entries)} solved "
                 f"(B's own status), {verdicts}, S1's library put back: "
                 f"{sum(e.get('tools') == 'reverted' for e in entries)}")
    from .recommend import merged, report                 # (it imports this module)
    if rec := merged(e.get("recommend") for e in entries):    # S1's recommender: how much of it S1 used
        lines.append(report(rec, never=True))
    cycles = [json.loads(p.read_text()) for p in sorted((Path(root) / "logs").glob("*/writer.json"))]
    if cycles:                                       # the writer's (writer.py): what became of its changes
        held = (f"{sum(c['result'] == 'accepted' and bool(c.get(k)) for c in cycles)} with {k} parts"
                for k in ("rejected", "deferred"))
        lines.append(f"writer cycles: {', '.join(f'{k} {v}' for k, v in Counter(c['result'] for c in cycles).items())}"
                     f"; accepted {', '.join(held)}")
    return "\n".join(lines)


# -- git (the experiment's own repo, never the main repo) ---------------------------------------------------
def git(root, *args, check=False):
    """git in ``root`` -> its CompletedProcess; ``check``: RuntimeError when it fails."""
    out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if check and out.returncode:
        raise RuntimeError(f"git {args[0]} in {root}: {(out.stderr or out.stdout).strip()[-500:]}")
    return out


def require_clean(root):
    """Keep operator edits and interrupted merges intact until the operator resolves them."""
    root = Path(root)
    if not (root / ".git").exists() or git(root, "rev-parse", "--verify", "HEAD").returncode:
        raise SystemExit(f"{root}: expected an experiment Git repository with a committed library")
    if git(root, "rev-parse", "-q", "--verify", "MERGE_HEAD").returncode == 0:
        raise SystemExit(f"{root}: resolve the unfinished merge before continuing")
    changes = git(root, "status", "--porcelain", "--untracked-files=no", "--", *EVOLVABLE, check=True).stdout
    # Tool discovery also imports untracked modules that Git ignore rules can hide.
    changes += git(root, "ls-files", "--others", "--", *EVOLVABLE, ":(exclude)tools/.scratch",
                   ":(exclude)**/__pycache__/**", check=True).stdout
    if changes:
        raise SystemExit(f"{root}: review and commit or set aside local library changes before continuing:\n"
                         + changes.rstrip())


def git_rev(root):
    if not (Path(root) / ".git").exists():
        return None
    out = git(root, "rev-parse", "--short", "HEAD")
    return out.stdout.strip() if out.returncode == 0 else None


def code_rev():
    """Include edits to the role prompts and seed files in the revision status."""
    rev = git_rev(REPO)
    dirty = git(REPO, "status", "--porcelain", "--", "coevolve", "robot", "tool_server", "tools")
    return f"{rev}-dirty" if rev and dirty.stdout.strip() else rev


def commit(root, land, message):
    """Commit reviewed files literally, handling file/directory transitions by removing old paths first."""
    if not land:
        return None
    if git(root, "diff", "--cached", "--quiet").returncode:
        raise RuntimeError("set aside staged changes before publishing a library update")
    paths = sorted(land, key=lambda p: land[p] is not None)
    git(root, "update-index", "--add", "--remove", "--", *paths, check=True)
    try:
        staged = git(root, "diff", "--cached", "--name-only", "--no-renames", "-z", check=True).stdout
        if not staged:
            return None
        if not set(staged.split("\0")[:-1]).issubset(land):
            raise RuntimeError("unexpected staged files during library update")
        git(root, "commit", "-m", message, check=True)
    except RuntimeError:
        git(root, "--literal-pathspecs", "reset", "-q", "HEAD", "--", *paths, check=True)
        raise
    return git_rev(root)


# -- tools/: snapshot, check, rollback ---------------------------------------------------------------------------
def entry(p):
    """File ``p`` as a snapshot holds it: ("file", mode, bytes) -- unreadable: b"", its mode tells -- or a link's
    ("symlink", target)."""
    if p.is_symlink():
        return ("symlink", os.readlink(p))
    try:
        data = p.read_bytes()
    except PermissionError:
        data = b""
    return ("file", stat.S_IMODE(p.stat().st_mode), data)


def files(base):
    """{relative path: ``entry``} of the files and links under ``base`` (none followed; no __pycache__, no .scratch)."""
    base = Path(base)
    return {p.relative_to(base).as_posix(): entry(p) for p in sorted(base.rglob("*")) if (p.is_symlink() or p.is_file())
            and not {"__pycache__", ".scratch"} & set(p.relative_to(base).parts)}


def tool_code_changed(paths):
    """Changes to tool implementations, including private helpers and package data."""
    return any(p.startswith("tools/") and not p.endswith(".md") for p in paths)


def write_atomic(path, text):
    """``text`` into ``path`` whole or not at all (a temp file beside it, renamed over it)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def transcripts(cwd):
    """Where the Claude CLI keeps the sessions whose cwd is ``cwd`` (every non-alphanumeric -> '-')."""
    base = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    return base / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(cwd))


def registration_error(root, python):
    """Import the candidate catalog and validate its MCP schemas in a read-only, offline sandbox."""
    from .hooks import BWRAP, jail, offline_view
    if not BWRAP:
        return "bubblewrap is required for isolated tool registration"
    try:
        with tempfile.TemporaryDirectory(prefix="coevolve-registration-") as directory:
            tmp = Path(directory)
            for name in ("robot", "tool_server"):
                shutil.copytree(REPO / name, tmp / name, ignore=IGNORE)
            # Resolve the shared runtime only. Never follow links supplied by a candidate on the host.
            shutil.copytree(Path(root) / "tools", tmp / "tools", symlinks=True, ignore=IGNORE)
            common = tmp / "tools/_common.py"
            common.unlink(missing_ok=True)
            shutil.copyfile(COMMON, common)
            env = {**{k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ},
                   "COHERE_RUNTIME_DIR": str(tmp / ".runtime")}
            mounts = offline_view(readable=[tmp], pythons=[python])
            argv = [*jail(mounts, "--unshare-all"), "--", python, "-B", "-c", REGISTRATION]
            proc = subprocess.run(argv, cwd=tmp, env=env, capture_output=True, text=True, timeout=120)
            if proc.returncode or proc.stdout.splitlines()[-1:] != ["registered"]:
                return (proc.stdout + proc.stderr).strip()[-3000:] or "tool registration did not complete"
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"{type(error).__name__}: {error}"
    return None


def tool_of(path, now):
    """The tool a file under tools/ belongs to: <name>.py, or any file of a package <name>/ (with __init__.py);
    Return None for private helpers and unrelated files."""
    head, _, rest = path.partition("/")
    if head.startswith(("_", ".")):
        return None
    if not rest:
        return head[:-3] if head.endswith(".py") else None
    return head if f"{head}/__init__.py" in now else None


# -- the writer's copy --------------------------------------------------------------------------------------
def contents(root, common=False):
    """The library, what the writer changes, under ``root`` (a run's root or the writer's copy) -> {path: ``entry``}:
    tools/ (but _common.py, the repo's, unless ``common``: an episode's start), S1's skill cards skills/s1_skills/,
    A's and B's skills/s2_skill.md and their pictures skills/images/s1_*, s2_*; a link or a file where one of their
    directories belongs too (never followed).  Nothing else of the writer's copy is ever merged."""
    root, out = Path(root), {}
    for top, keep in (("tools", lambda p: common or p.split("/")[0] != "_common.py"),
                      (SKILLS, lambda p: p in ("s1_skills", "s2_skill.md", "images")
                       or p.startswith(("s1_skills/", "images/s1_", "images/s2_")))):
        if (root / top).is_symlink() or (root / top).is_file():
            out[top] = entry(root / top)
        else:
            out.update((f"{top}/{p}", d) for p, d in files(root / top).items() if keep(p))
    return out


def changes(before, after):
    """{path: its content in ``after``, None = deleted} of every path that differs (``contents`` dicts)."""
    return {p: after.get(p) for p in sorted(set(before) | set(after)) if before.get(p) != after.get(p)}


def put(root, delta):
    """Write ``delta`` ({path: ``entry`` / None = delete}) under ``root``, deletions first: a link or a file where a
    directory belongs is gone before anything is written there (``contents`` lists them: no link is followed); a
    directory where a file belongs goes whole (with what ``files`` does not list: __pycache__); a directory left
    empty by a deletion goes too.  (The writer's gate lets no new link through: a link comes from the live library.)"""
    root = Path(root)
    for path, data in sorted(delta.items(), key=lambda item: item[1] is not None):
        p = root / path
        if p.is_symlink() or p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)
        if data is None:
            while p.parent != root and p.parent.is_dir() and not any(p.parent.iterdir()):
                p = p.parent
                p.rmdir()
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        if data[0] == "symlink":
            p.symlink_to(data[1])
        else:
            p.write_bytes(data[2])
            p.chmod(data[1])


def summary_line(tools, name):
    """The first line of tool ``name``'s docstring (tools/<name>.py or tools/<name>/__init__.py in ``tools``), or ""."""
    try:
        return (ast.get_docstring(ast.parse((tools.get(f"{name}.py") or tools.get(f"{name}/__init__.py"))[-1]))
                or "").strip().splitlines()[0]
    except (TypeError, ValueError, SyntaxError, IndexError):
        return ""


def changelog(before, delta):
    """What S1 is told of a change of its library (the library ``before`` it, ``delta``): one line per tool added,
    changed or removed (with its docstring's first line) and per skill card (with its ``when``; ``common`` too); ""
    when nothing of that changed (helpers, tools.md, A's and B's s2_skill.md only)."""
    after = {p: d for p, d in {**before, **delta}.items() if d is not None}
    old, new = ({p[6:]: d for p, d in lib.items() if p.startswith("tools/")} for lib in (before, after))
    lines = []
    for name in sorted({tool_of(p[6:], new) or tool_of(p[6:], old)
                        for p in delta if p.startswith("tools/")} - {None}):
        had, has = (any(tool_of(p, tools) == name for p in tools) for tools in (old, new))
        line = summary_line(new, name) if has else ""
        lines.append(f"- {'removed' if not has else 'new' if not had else 'changed'} tool `{name}`"
                     + (f": {line}" if line else ""))
    for path, data in delta.items():
        if path.startswith(f"{SKILLS}/s1_skills/") and path.endswith(".md"):
            try:
                when = lookup.read_card(Path(path), data[-1].decode())["when"] if data else ""
            except (ValueError, UnicodeDecodeError):
                when = ""
            lines.append(f"- {'removed' if data is None else 'new' if path not in before else 'changed'} skill card "
                         f"`{Path(path).stem}`" + (f": {when}" if when else ""))
    return ("[library update] Your tools and skill cards changed since your last episode (tools/tools.md Part 2 and "
            "the cards have the details):\n" + "\n".join(lines)) if lines else ""


def s1_news(root, start):
    """S1's ``[library update]`` for an episode starting on library ``start`` (``contents(root, common=True)``, after
    the fleet sync and the writer's merge): every change since the library its last changelog went out on
    (``S1_SEEN``) -- the writer's merges and the fleet's alike.  The first episode: none (its library is the start).
    -> (the changelog or "", what records it delivered: Bus.on_news, once a goal carried it)."""
    seen, old = Path(root) / S1_SEEN, Path(root) / S1_SEEN.with_name(S1_SEEN.name + ".old")
    if not seen.is_dir() and old.is_dir():              # a crash between copy_whole's two renames
        old.rename(seen)
    if not seen.is_dir():
        copy_whole(seen, start)
        return "", None
    before = contents(seen, common=True)
    return changelog(before, changes(before, start)), lambda: copy_whole(seen, start)


def copy_whole(dest, lib):
    """``lib`` (a ``contents`` dict) as directory ``dest``, whole or not at all (built aside, then renamed in: a crash
    leaves the old copy or none, never a partial one)."""
    dest = Path(dest)
    tmp, old = dest.with_name(dest.name + ".tmp"), dest.with_name(dest.name + ".old")
    for d in (tmp, old):
        shutil.rmtree(d, ignore_errors=True)
    put(tmp, lib)
    tmp.mkdir(parents=True, exist_ok=True)              # an empty library too
    if dest.exists():
        dest.rename(old)
    tmp.rename(dest)
    shutil.rmtree(old, ignore_errors=True)


def patch(before, delta):
    """``delta`` against ``before`` as a unified diff (paths a/<path>, b/<path>; a binary file, a link: one line; a
    mode: one line)."""
    out = []
    for path, new in delta.items():
        old = before.get(path)
        if old and new and old[0] == new[0] == "file" and old[1] != new[1]:
            out.append(f"mode of {path}: {old[1]:o} -> {new[1]:o}\n")
            if old[2] == new[2]:
                continue
        try:
            a, b = ("" if x is None else x[-1].decode() for x in (old, new))
        except (AttributeError, UnicodeDecodeError):
            out.append(f"Binary file {path}: {'added' if old is None else 'deleted' if new is None else 'changed'}\n")
            continue
        out += (line if line.endswith("\n") else line + "\n" for line in difflib.unified_diff(
            a.splitlines(True), b.splitlines(True), "/dev/null" if old is None else f"a/{path}",
            "/dev/null" if new is None else f"b/{path}"))
    return "".join(out)
