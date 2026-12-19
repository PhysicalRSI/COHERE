"""Discover, validate and refresh the tools in an experiment library."""
from __future__ import annotations

import hashlib
import importlib
import os
from pathlib import Path
import sys
import threading

from tool_server.schema import validate_tool
from tools._common import SkillError

REPO = Path(__file__).resolve().parent.parent
FIXED_TOOLS = frozenset(("listen", "lookup", "status", "observe", "observe_depth", "geometry", "measure_3d",
                         "preview_grasp", "finish_session", "emergency_stop", "queue", "reachable"))

REGISTRY_LOCK = threading.RLock()
_SKILL_CACHE: dict[str, tuple[tuple, object]] = {}     # stem -> (fingerprint, module)
_HELPER_CACHE: dict[str, tuple] = {}                   # helper stem -> fingerprint


def tools_root() -> Path:
    """Active ``tools/`` parent directory (``$COHERE_TOOLS_ROOT`` at call time, else ``REPO``)."""
    return Path(os.environ.get("COHERE_TOOLS_ROOT") or REPO).resolve()


def _is_valid_skill_name(name) -> bool:
    return isinstance(name, str) and name.isidentifier() and not name.startswith("_")


def _file_sig(path: Path) -> tuple:
    st = path.stat()
    return (st.st_mtime_ns, st.st_size, hashlib.sha1(path.read_bytes()).digest())


def _clear_pyc(py_dir: Path, stem: str) -> None:
    pycache = py_dir / "__pycache__"
    if not pycache.is_dir():
        return
    for pyc in pycache.glob(f"{stem}.*.pyc"):
        try:
            pyc.unlink()
        except OSError:
            pass


def _prepare_tools_pkg(root: Path) -> None:
    """Ensure ``root`` leads ``sys.path`` and ``tools.__path__`` searches ``root/tools`` before ``REPO/tools``."""
    import tools as tools_pkg

    root_s, repo_s = str(root), str(REPO)
    if repo_s not in sys.path:
        sys.path.insert(0, repo_s)
    if not sys.path or sys.path[0] != root_s:
        try:
            sys.path.remove(root_s)
        except ValueError:
            pass
        sys.path.insert(0, root_s)
    desired = list(dict.fromkeys([str(root / "tools"), str(REPO / "tools")]))
    if list(getattr(tools_pkg, "__path__", ())) != desired:
        tools_pkg.__path__[:] = desired
        importlib.invalidate_caches()

    # Refresh modified non-_common helper modules (tools/_*.py) so edited helpers reload cleanly too
    base = root / "tools"
    if base.is_dir():
        for helper in sorted(base.glob("_*.py")):
            hstem = helper.stem
            if hstem in ("__init__", "_common") or not hstem.isidentifier():
                continue
            try:
                hsig = (root_s, _file_sig(helper))
            except OSError:
                continue
            prev = _HELPER_CACHE.get(hstem)
            if prev is not None and prev != hsig:
                sys.modules.pop(f"tools.{hstem}", None)
                if hasattr(tools_pkg, hstem):
                    delattr(tools_pkg, hstem)
                _clear_pyc(base, hstem)
                importlib.invalidate_caches()
            _HELPER_CACHE[hstem] = hsig


def _skill_fingerprint(root: Path, stem: str):
    """-> (entry_path, is_pkg, fingerprint) for ``tools/<stem>.py`` or ``tools/<stem>/__init__.py``, else None."""
    base = root / "tools"
    pkg_dir = base / stem
    pkg_init = pkg_dir / "__init__.py"
    py_file = base / f"{stem}.py"
    try:
        if pkg_init.is_file():
            files = sorted(p for p in pkg_dir.rglob("*.py") if "__pycache__" not in p.parts)
            sig = (str(root), "pkg", tuple((str(p.relative_to(pkg_dir)), *_file_sig(p)) for p in files))
            return pkg_init, True, sig
        if py_file.is_file():
            return py_file, False, (str(root), "mod", _file_sig(py_file))
    except OSError:
        return None
    return None


def _evict_skill(root: Path, stem: str, is_pkg: bool) -> None:
    import tools as tools_pkg

    if stem == "_common":
        return
    prefix = f"tools.{stem}."
    for mod_name in [k for k in list(sys.modules) if k == f"tools.{stem}" or k.startswith(prefix)]:
        sys.modules.pop(mod_name, None)
    if hasattr(tools_pkg, stem):
        delattr(tools_pkg, stem)
    base = root / "tools"
    if is_pkg and (base / stem).is_dir():
        for sub in (base / stem).rglob("*.py"):
            if "__pycache__" not in sub.parts:
                _clear_pyc(sub.parent, sub.stem)
    else:
        _clear_pyc(base, stem)
    importlib.invalidate_caches()


def _import_stem(root: Path, stem: str, info):
    entry_path, is_pkg, sig = info
    mod_name = f"tools.{stem}"
    cached = _SKILL_CACHE.get(stem)
    existing = sys.modules.get(mod_name)
    if cached is not None and cached[0] == sig and existing is cached[1]:
        return cached[1]
    if cached is None and getattr(existing, "__file__", None) == str(entry_path):
        module = existing
    else:
        _evict_skill(root, stem, is_pkg)
        module = importlib.import_module(mod_name)
    try:
        validate_tool(module, stem)
    except Exception:
        _evict_skill(root, stem, is_pkg)
        raise
    _SKILL_CACHE[stem] = (sig, module)
    return module


def _registered(root, stem):
    """Load one unambiguous, public module or package and verify its identity."""
    base = root / "tools"
    if stem in FIXED_TOOLS:
        raise SkillError(f"tools.{stem}: reserved by the tool server", "INVALID_ARGS")
    if (base / f"{stem}.py").is_file() and (base / stem / "__init__.py").is_file():
        raise SkillError(f"duplicate tool module and package: {stem}", "INVALID_ARGS")
    info = _skill_fingerprint(root, stem)
    if info is None:
        raise SkillError(f"unknown skill {stem!r} in {base}", "INVALID_ARGS")
    try:
        return _import_stem(root, stem, info)
    except Exception as error:
        raise SkillError(f"tools.{stem}: {type(error).__name__}: {error}", "INVALID_ARGS") from error


def discover_skills(*, strict=False) -> dict[str, object]:
    """Refresh the catalog. The review check rejects invalid tools instead of silently omitting them."""
    with REGISTRY_LOCK:
        root = tools_root()
        base = root / "tools"
        if not base.is_dir():
            if strict:
                raise SkillError("missing tools directory", "INVALID_ARGS")
            return {}
        _prepare_tools_pkg(root)
        names = {path.stem for path in base.glob("*.py")}
        names.update(path.parent.name for path in base.glob("*/__init__.py"))
        candidates = set()
        for stem in sorted(names):
            if _is_valid_skill_name(stem):
                candidates.add(stem)
            elif strict and not stem.startswith(("_", ".")):
                raise SkillError(f"invalid skill name {stem!r}", "INVALID_ARGS")
        for stale in set(_SKILL_CACHE) - candidates:
            _SKILL_CACHE.pop(stale, None)
            _evict_skill(root, stale, is_pkg=True)
        skills = {}
        for stem in sorted(candidates):
            try:
                skills[stem] = _registered(root, stem)
            except SkillError as error:
                if strict:
                    raise
                print(f"tool_server: skipping tools/{stem}: {error}", file=sys.stderr)
        return skills


def load_skill(name: str, *, strict: bool = False):
    """Return one registered tool, or raise SkillError in strict mode."""
    try:
        if not _is_valid_skill_name(name):
            raise SkillError(f"invalid skill name {name!r}", "INVALID_ARGS")
        with REGISTRY_LOCK:
            root = tools_root()
            _prepare_tools_pkg(root)
            return _registered(root, name)
    except SkillError:
        if strict:
            raise
        return None
