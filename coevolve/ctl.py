"""Schema validation and completion signals for robot, writer and reviewer phases."""
from __future__ import annotations

import jsonschema

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["status", "summary"],
          "properties": {"status": {"enum": ["ok", "failed"]}, "summary": {"type": "string", "minLength": 1}}}
JUDGE_SCHEMA = {**SCHEMA, "required": [*SCHEMA["required"], "verdict"],
                "properties": {**SCHEMA["properties"], "verdict": {"enum": ["success", "failure"]}}}
STRINGS = {"type": "array", "items": {"type": "string", "minLength": 1}}
REVIEW_SCHEMA = {**SCHEMA, "required": [*SCHEMA["required"], "verdict", "reject", "defer", "findings"],
                 "properties": {**SCHEMA["properties"], "verdict": {"enum": ["accept", "reject"]}, "reject": STRINGS,
                                "defer": STRINGS, "findings": STRINGS}}
DESCRIPTION = "End this phase: status ok|failed and a short summary of what was done and the final state."
JUDGE_DESCRIPTION = ("End the judge phase: verdict success|failure (did B achieve the task, as you observed it), "
                     "status ok|failed (whether you could judge it; failed: verdict failure, not counted) and a short "
                     "summary (why).")
REVIEW_DESCRIPTION = ("End the review: verdict accept (merged without the parts in reject and defer) | reject (the "
                      "whole change); reject and defer: the files of the parts rejected and deferred -- whole files "
                      "relative to the library root, e.g. tools/foo.py or "
                      "skills/s1_skills/foo.md; [] for none; both ignored on a reject verdict --, findings (one string "
                      "each; [] for none), status ok|failed (failed: you could not review it; counts as a reject) and "
                      "a short summary.")
OPEN_GOAL = "accepted; this phase ends once S1 closes its current goal"


def spec(judge, review):
    if review:
        return REVIEW_DESCRIPTION, REVIEW_SCHEMA
    if judge:
        return JUDGE_DESCRIPTION, JUDGE_SCHEMA
    return DESCRIPTION, SCHEMA


def validate(args, judge=False, review=False):
    """-> error message or None.  (The SDK's MCP server checks the same schema before the handler runs: a judge
    phase_done without verdict gets "'verdict' is a required property", another phase's with one "Additional
    properties are not allowed ('verdict' was unexpected)", as a tool error the model can call again after.)"""
    try:
        jsonschema.validate(args, spec(judge, review)[1])
    except jsonschema.ValidationError as error:
        path = ".".join(str(p) for p in error.absolute_path)
        return f"invalid input{' (' + path + ')' if path else ''}: {error.message}"
    return None


def handler(on_accept, judge=False, goal_open=None, review=False, guard=None):
    """Validate the message before accepting the completion."""
    async def handle(args):
        error = validate(args, judge, review)
        if error:
            text = f"rejected: {error}. Fix the input and call phase_done again."
        elif guard and (error := guard(args)):
            text = f"rejected: {error}"
        else:
            on_accept(args)
            text = "accepted"
            if goal_open and goal_open():
                text = OPEN_GOAL
        return {"content": [{"type": "text", "text": text}], "is_error": bool(error)}
    return handle


def server(on_accept, judge=False, goal_open=None, review=False, guard=None):
    """In-process MCP server ``ctl`` with the one tool ``phase_done`` (the judge phase's: with ``verdict``; the review
    phase's: with ``verdict``, ``reject``, ``defer`` and ``findings``)."""
    from claude_agent_sdk import create_sdk_mcp_server, tool
    description, schema = spec(judge, review)
    return create_sdk_mcp_server("ctl", tools=[tool("phase_done", description, schema)(
        handler(on_accept, judge, goal_open, review, guard))])
