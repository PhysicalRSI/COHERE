"""CLI: python -m model_adapters {list | chat TARGET PROMPT ... | decide TARGET ...}

TARGET = system1/2, an adapter name (deepseek, gemini) or a model id (deepseek-flash).
chat / decide print exactly one JSON line; on failure {"ok": false, "error": {...}}
and exit code 1.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import (adapter_class, available_adapters, get_model, load_systems, resolve, systems_file,
               user)
from .base import ModelError, key_present, keys_file


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False))


def cmd_list(a) -> int:
    out = {"keys_file": str(keys_file()), "systems_file": str(systems_file()), "adapters": {},
           "systems": {}}
    for name in available_adapters():
        cls = adapter_class(name)
        out["adapters"][name] = {
            "base_url": cls.BASE_URL, "default_model": cls.DEFAULT_MODEL,
            "api_key_env": cls.API_KEY_ENV,
            "key_present": key_present(cls.API_KEY_ENV) if cls.API_KEY_ENV else None,
            "models": {m: {"capabilities": {**cls.DEFAULT_CAPABILITIES, **i.get("capabilities", {})},
                           "price": i.get("price"), "notes": i.get("notes", "")}
                       for m, i in cls.MODELS.items()}}
    try:
        out["systems"] = {role: {"adapter": cfg["adapter"], "model": cfg.get("model")}
                          for role, cfg in load_systems().items()}
    except ModelError as e:
        out["systems"] = {"error": e.to_dict()}
    if a.json:
        _print(out)
        return 0
    print(f"keys file:    {out['keys_file']}\nsystems file: {out['systems_file']}\n")
    for name, ad in out["adapters"].items():
        print(f"[{name}] {ad['base_url']}  key {ad['api_key_env']}: "
              f"{'present' if ad['key_present'] else 'MISSING'}  default={ad['default_model']}")
        for m, i in ad["models"].items():
            caps = ",".join(k for k, v in i["capabilities"].items() if v) or "-"
            print(f"  {m:<20} caps={caps:<32} price={i['price']}  {i['notes']}")
    print("\nsystems:")
    for s, cfg in out["systems"].items():
        print(f"  {s}: {json.dumps(cfg, ensure_ascii=False)}")
    return 0


def _model(a):
    opts = {}
    if getattr(a, "max_retries", None) is not None:
        opts["max_retries"] = a.max_retries
    if a.model:
        if a.target not in available_adapters():
            raise ModelError("config", "--model only applies when TARGET is an adapter name")
        return get_model(a.target, a.model, **opts)
    return resolve(a.target, **opts)


def _read_object(path):
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ModelError("config", f"cannot read {path}: {error}") from None
    if not isinstance(value, dict):
        raise ModelError("config", f"expected a JSON object in {path}")
    return value


def cmd_decide(a) -> int:
    m = _model(a)
    if not hasattr(m, "decide"):
        raise ModelError("config", f"{m.NAME}:{m.model} has no decide(); use chat")
    questions = _read_object(a.questions_file) if a.questions_file else {}
    if a.yes_no:
        questions["yes_no"] = {"type": "noul", "instructions": a.yes_no}
    if a.choice:
        opts = {}
        for o in a.option:
            k, _, v = o.partition("=")
            opts[k] = v
        questions["choice"] = {"type": "choice", "instructions": a.choice, "criteria": opts}
    if a.score:
        questions["score"] = {"type": "score", "instructions": a.score, "criteria": a.level}
    if not questions:
        raise ModelError("bad_request", "give --yes-no, --choice/--option, --score/--level "
                                        "or --questions-file")
    parts = [{"type": "text", "text": t} for t in a.text]
    parts += [{"type": "image", "path": str(Path(p).expanduser().resolve())} for p in a.image]
    _print(m.decide(parts, questions).to_dict())
    return 0


def cmd_chat(a) -> int:
    m = _model(a)
    msgs = [user(a.prompt, images=a.image)]
    if a.json_schema:
        schema = _read_object(a.json_schema)
        r = m.chat_json(msgs, schema, system=a.system, max_tokens=a.max_tokens,
                        return_response=True)
    else:
        r = m.chat(msgs, system=a.system, max_tokens=a.max_tokens)
    _print(r.to_dict())
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m model_adapters")
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("list", help="adapters, models, key presence, systems mapping")
    pl.add_argument("--json", action="store_true")
    sp = sub.add_parser("chat", help="send a prompt to a chat model")
    sp.add_argument("target", help="system1/2 | adapter | model id")
    sp.add_argument("prompt")
    sp.add_argument("--image", action="append", default=[], help="image file (repeatable)")
    sp.add_argument("--system", default=None)
    sp.add_argument("--json-schema", default=None, help="JSON Schema file -> chat_json")
    sp.add_argument("--model", default=None, help="model id when TARGET is an adapter")
    sp.add_argument("--max-tokens", type=int, default=None)
    sp.add_argument("--max-retries", type=int, default=None, help="SDK retries")
    sd = sub.add_parser("decide", help="closed-set questions (gemini)")
    sd.add_argument("target")
    sd.add_argument("--model", default=None)
    sd.add_argument("--max-retries", type=int, default=None)
    sd.add_argument("--image", action="append", default=[])
    sd.add_argument("--text", action="append", default=[])
    sd.add_argument("--yes-no", default=None, help="yes/no question (qid 'yes_no')")
    sd.add_argument("--choice", default=None, help="choice question (qid 'choice')")
    sd.add_argument("--option", action="append", default=[], help="id=description (repeatable)")
    sd.add_argument("--score", default=None, help="score question (qid 'score')")
    sd.add_argument("--level", action="append", default=[], help="level description, low->high")
    sd.add_argument("--questions-file", default=None)
    a = p.parse_args(argv)
    try:
        return {"list": cmd_list, "chat": cmd_chat,
                "decide": cmd_decide}[a.cmd](a)
    except ModelError as e:
        _print({"ok": False, "error": e.to_dict()})
        return 1


if __name__ == "__main__":
    sys.exit(main())
