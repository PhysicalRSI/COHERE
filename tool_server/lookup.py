"""S1's on-demand retrieval (the ``lookup`` MCP tool): BM25 over three kinds of documents of a run root.

* skill: the cards ``skills/s1_skills/<name>.md`` -- front matter ``name`` (the file stem: lowercase letters, digits,
  -) and ``when`` (one sentence: the situation it applies to) between two ``---`` lines, then a free markdown body;
  indexed: name + when + body (``read_card`` / ``cards``, also for the orchestrator and the gate).  The card
  ``common`` is always in S1's system prompt in full: never listed or searched here.
* tool: the tools the server registers (name + description + parameter names / descriptions; passed in by it), each
  with its entry of the manual's Part 2 (evolved tools: a ``### <name>`` section), so a query matching any of them finds
  the tool itself; the hit's where: its parameters, then the entry's lines.
* manual: ``tools/tools.md`` cut at its markdown headings (heading + its text, with its line range); those Part 2
  entries only when the manual alone is searched (no double hits).

Pure Python; the corpus is small, so it is rebuilt on every call.
"""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import re

CARDS = "skills/s1_skills"
COMMON = "common"                     # the card in S1's system prompt in full (coevolve): not in ``cards``
MANUAL = "tools/tools.md"
KINDS = ("skill", "tool", "manual")
NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
WORD = re.compile(r"[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*")
CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
HEADING = re.compile(r"#{1,6}\s+(.+)")
PART2 = re.compile(r"Part 2\b")           # tools.md's last part: the evolved tools, one ``### <name>`` entry each
ABBREVIATIONS = ("e.g", "i.e", "etc", "vs", "cf", "approx")   # their dot ends no sentence (nor a decimal's: 0.5 m)
SENTENCE_END = re.compile("".join(rf"(?<!\b{re.escape(a)})" for a in ABBREVIATIONS) + r"(?<!\.)\.(?:\s|$)", re.I)
STOP = frozenset("a an and are as at be by for from if in into is it its of on or that the then this to with".split())
K1, B = 1.5, 0.75                     # BM25
SUMMARY_CHARS = 120


def tokens(text):
    """Lowercase alphanumeric terms: an identifier's snake_case / camelCase / hyphen parts (a plural s dropped), plus
    the whole identifier when it has several parts; stopwords out."""
    out = []
    for word in WORD.findall(text):
        parts = [p.lower() for piece in re.split(r"[_-]", word) for p in CAMEL.split(piece) if p]
        out += [p[:-1] if len(p) > 3 and p.endswith("s") and not p.endswith(("ss", "us", "is")) else p
                for p in parts if p not in STOP]
        if len(parts) > 1:
            out.append(word.lower())
    return out


def read_card(path, text=None):
    """A skill card -> {"name", "when", "body"}; ValueError with a short reason when it is malformed.  ``text``: check
    that as the file's content instead of reading it (the gate, before a Write / Edit)."""
    path = Path(path)
    lines = (path.read_text(encoding="utf-8") if text is None else text).splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("no front matter: the first line must be ---")
    close = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if close is None:
        raise ValueError("front matter not closed by a --- line")
    meta = {}
    for n, line in enumerate(lines[1:close], 2):
        if not line.strip():
            continue
        key, colon, value = (s.strip() for s in line.partition(":"))
        if not colon or key not in ("name", "when"):
            raise ValueError(f"line {n}: expected 'name: ...' or 'when: ...'")
        if key in meta:
            raise ValueError(f"line {n}: {key} given twice")
        meta[key] = value
    for key in ("name", "when"):
        if not meta.get(key):
            raise ValueError(f"no {key}")
    if not NAME.fullmatch(meta["name"]):
        raise ValueError(f"name {meta['name']!r}: lowercase letters, digits and - only")
    if meta["name"] != path.stem:
        raise ValueError(f"name {meta['name']!r} is not the file name {path.name}")
    body = "\n".join(lines[close + 1:]).strip()
    if not body:
        raise ValueError("empty body")
    return {"name": meta["name"], "when": meta["when"], "body": body}


def cards(root):
    """The well-formed cards of ``root``/skills/s1_skills but ``common``, by name (malformed or unreadable ones
    skipped)."""
    out = []
    for path in sorted((Path(root) / CARDS).glob("*.md")):
        if path.stem == COMMON:
            continue
        try:
            out.append(read_card(path))
        except (OSError, ValueError):
            continue
    return out


def _first_sentence(text, cut=SUMMARY_CHARS):
    """The first sentence of the first prose line (tables, fences, headings skipped; a list marker and bold dropped),
    else ``table: <its header>``; past ``cut`` characters cut with an ellipsis (None: whole)."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    prose = [line for line in lines if not line.startswith(("|", "```", "#"))]
    if prose:
        line = re.sub(r"^(?:[-*>]|\d+\.)\s+", "", prose[0]).replace("**", "")
        line = SENTENCE_END.split(line, maxsplit=1)[0].strip()
    else:
        line = "table: " + " | ".join(c.strip() for c in lines[0].strip("|").split("|")) if lines else ""
    return line if not cut or len(line) <= cut else line[:cut - 1].rstrip() + "…"


def _sections(root):
    """tools/tools.md cut at its headings (not inside code fences) -> [(heading, text, first line, last line, in Part
    2)]."""
    try:
        lines = (root / MANUAL).read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return []
    heads, fence, part2 = [], False, None
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            fence = not fence
        elif not fence and (head := HEADING.fullmatch(line)):
            heads.append(i)
            if part2 is None and PART2.match(head.group(1)):
                part2 = i
    out = []
    for n, i in enumerate(heads):
        end = heads[n + 1] if n + 1 < len(heads) else len(lines)
        while end > i + 1 and not lines[end - 1].strip():
            end -= 1
        if end > i + 1:                       # a heading with no text of its own is not a document
            out.append((HEADING.fullmatch(lines[i]).group(1).strip(), "\n".join(lines[i + 1:end]), i + 1, end,
                        part2 is not None and i > part2))
    return out


def _entry(head, part2, tools):
    """The tool whose Part 2 entry a section is (its heading's first word, backticks off: ``### grip_watch``,
    ``### move_to_pose (a fix)``), or None."""
    name = (head.split() or [""])[0].strip("`")
    return name if part2 and name in tools else None


def _documents(root, kind, tools):
    """[(hit without score, head text, body text)]: the head (name, when / heading) counts twice."""
    docs = []
    if kind in (None, "skill"):
        docs += [({"kind": "skill", "name": c["name"], "summary": c["when"], "where": f"{CARDS}/{c['name']}.md"},
                  f"{c['name']} {c['when']}", c["body"]) for c in cards(root)]
    sections = _sections(root) if kind != "skill" else []
    entries = {}                              # a tool's Part 2 entries: [(text, its lines)]
    for head, text, a, b, part2 in sections:
        if name := _entry(head, part2, tools):
            entries.setdefault(name, []).append((f"{head} {text}", f"{MANUAL}:{a}-{b}"))
    if kind in (None, "tool"):
        for name, (description, schema) in tools.items():
            props, required = schema.get("properties") or {}, set(schema.get("required") or ())
            params = " ".join(p if p in required else f"{p}?" for p in props) or "no parameters"
            mine = entries.get(name, [])
            text = " ".join([description, *(f"{p} {v.get('description', '')}" for p, v in props.items()),
                             *(t for t, _ in mine)])
            docs.append(({"kind": "tool", "name": name, "summary": _first_sentence(description),
                          "where": "; ".join([params, *(lines for _, lines in mine)])}, name, text))
    if kind in (None, "manual"):
        docs += [({"kind": "manual", "name": head, "summary": _first_sentence(text), "where": f"{MANUAL}:{a}-{b}"},
                  head, text) for head, text, a, b, part2 in sections if kind or not _entry(head, part2, tools)]
    return docs


def search(root, query, kind=None, k=5, tools=None):
    """The ``k`` best BM25 hits of ``query`` among ``root``'s skill cards, ``tools`` ({name: (description, input
    schema)}) and tools/tools.md sections (only ``kind`` ones when given) -> [{kind, name, summary, where, score}],
    best first; [] when nothing matches.  ValueError: an unknown kind, a query without words."""
    if kind not in (None, *KINDS):
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    terms = set(tokens(query))
    if not terms:
        raise ValueError(f"query {query!r} has no words to search for")
    docs = [(hit, tokens(head) * 2 + tokens(body)) for hit, head, body in _documents(Path(root), kind, tools or {})]
    if not docs:
        return []
    avg = sum(len(t) for _, t in docs) / len(docs) or 1.0
    df = Counter(term for _, t in docs for term in terms & set(t))
    hits = []
    for hit, doc in docs:
        tf = Counter(term for term in doc if term in terms)
        score = sum(math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                    * f * (K1 + 1) / (f + K1 * (1 - B + B * len(doc) / avg)) for term, f in tf.items())
        if score > 0:
            hits.append({**hit, "score": round(score, 3)})
    hits.sort(key=lambda h: -h["score"])
    return hits[:k]
