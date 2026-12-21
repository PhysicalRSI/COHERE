"""Operator deletions shared by an experiment's writers. Only explicit registrations count.

logs/operator.json keeps each commit's intent and per-path deletions, so a new experiment
can inherit the rules without inheriting the git history. Only the intent goes into prompts.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess

from . import library


def _path(root):
    return (library.fleet_of(root) or Path(root)) / "logs/operator.json"


def _strings(items):
    return isinstance(items, list) and all(isinstance(s, str) and s.strip() for s in items)


def _validate(rules):
    seen = set()
    if not isinstance(rules, list):
        raise ValueError("expected a list of operator decisions")
    for r in rules:
        if not (isinstance(r, dict) and _strings([r.get("rev"), r.get("instruction")])
                and re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", r["rev"]) and r["rev"] not in seen
                and _strings(r.get("patterns")) and isinstance(r.get("paths"), dict) and r["paths"]):
            raise ValueError("invalid or duplicate operator decision in logs/operator.json")
        seen.add(r["rev"])
        for path, lines in r["paths"].items():
            if (path.partition("/")[0] not in library.EVOLVABLE or ".." in Path(path).parts
                    or len(Path(path).parts) < 2 or (lines is not None and not _strings(lines))):
                raise ValueError(f"invalid protected path or deletion in logs/operator.json: {path!r}")
        for pattern in r["patterns"]:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid operator pattern {pattern!r}: {exc}") from exc


def load(root):
    path = _path(root)
    try:
        rules = json.loads(path.read_text())
    except FileNotFoundError:
        return []
    _validate(rules)
    return rules


def _save(root, rules):
    _validate(rules)
    library.write_atomic(_path(root), json.dumps(rules, indent=2, ensure_ascii=False) + "\n")


def inherit(src, dest):
    if rules := load(src):
        _save(dest, rules)


def entry(root, rev, path):
    """The git version of a library.entry. Read the blob itself, never follow a link."""
    row = library.git(root, "ls-tree", "-z", rev, "--", f":(literal){path}", check=True).stdout
    if not row:
        return None
    mode, kind, oid = row.partition("\t")[0].split()
    if kind != "blob":
        return None
    blob = subprocess.run(["git", "-C", str(root), "cat-file", "blob", oid], capture_output=True)
    if blob.returncode:
        raise RuntimeError(f"cannot read {rev}:{path}: {blob.stderr.decode(errors='replace')}")
    if mode == "120000":
        return ("symlink", os.fsdecode(blob.stdout))
    return ("file", int(mode, 8) & 0o777, blob.stdout)


def _lines(data):
    """Distinct nonblank text lines, ignoring indentation. Binary files only have path protection."""
    if not data or data[0] != "file" or b"\0" in data[2]:
        return set()
    try:
        return {s for line in data[2].decode().splitlines() if (s := line.strip())}
    except UnicodeDecodeError:
        return set()


def register(root, rev, instruction, patterns=()):
    """Register or replace one operator decision for a commit on the experiment's shared HEAD."""
    root = library.fleet_of(root) or Path(root)
    if not (root / ".git").exists():
        raise ValueError(f"no experiment git repository at {root}")
    if not _strings([rev, instruction]) or not isinstance(patterns, (list, tuple)):
        raise ValueError("provide a revision, an instruction and a list of optional patterns")
    sha = library.git(root, "rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}", check=True).stdout.strip()
    if library.git(root, "merge-base", "--is-ancestor", sha, "HEAD").returncode:
        raise ValueError(f"{sha} is outside the experiment's HEAD history")
    parent = sha + "^1"
    changed = library.git(root, "diff", "--no-renames", "--name-status", "-z", parent, sha,
                          "--", *library.EVOLVABLE, check=True).stdout
    paths = {}
    fields = iter(changed.split("\0"))
    for status, path in zip(fields, fields):
        if status == "D":
            paths[path] = None
        elif status == "A":
            paths[path] = []
        else:
            paths[path] = sorted(_lines(entry(root, parent, path)) - _lines(entry(root, sha, path)))
    if not paths:
        raise ValueError(f"{sha} did not change the library")
    rule = dict(rev=sha, instruction=instruction.strip(), patterns=list(patterns), paths=paths)
    _save(root, [r for r in load(root) if r["rev"] != sha] + [rule])
    return rule


def release(root, rev):
    """Remove exactly one record by its stored SHA or a unique prefix, even after --from."""
    rules = load(root)
    if not _strings([rev]):
        raise ValueError("supply a commit ID or unique prefix")
    matches = [r for r in rules if r["rev"].startswith(rev.lower())]
    if len(matches) != 1:
        raise ValueError(f"expected one protected commit matching {rev!r}, found {len(matches)}")
    rules.remove(matches[0])
    _save(root, rules)
    return matches[0]


def message(rules):
    if not rules:
        return ""
    return ("Operator decisions override earlier rounds, drafts and instructions to redo conflicts. "
            "Do not restore deleted material. Reject attempts to rephrase or relocate it.\n" +
            "\n".join(f"- {s}" for s in dict.fromkeys(r["instruction"] for r in rules)))


def _restores(rules, path, old, new, patterns=()):
    if not new or old == new:
        return False
    if path.startswith("tools/tools.md#"):
        path = "tools/tools.md"
    removed = [r["paths"][path] for r in rules if path in r["paths"]]
    if old is None and None in removed:
        return True
    if not removed and not patterns:
        return False
    added = _lines(new) - _lines(old)
    return (any(added.intersection(lines) for lines in removed if lines)
            or any(re.search(p, line) for p in patterns for line in added))


def stale(rules, path, base, live):
    """Would restoring the draft's base over live undo a recorded deletion on this path?"""
    return _restores(rules, path, live, base)


def blocked(rules, before, delta):
    """Paths that restore removed files or lines, or add text matching an explicit library-wide pattern."""
    patterns = [p for r in rules for p in r["patterns"]]
    return {path for path, new in delta.items() if _restores(rules, path, before.get(path), new, patterns)}
