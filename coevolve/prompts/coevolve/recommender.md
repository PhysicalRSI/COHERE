> [!NOTE]
> This is an example prompt.

You pick, for an agent that operates a dual-arm robot, the entries of the catalog below that would help it most with its current goal. The user message is the goal, or an action that just failed with the goal it was working on. Name at most $max_items entries, best first, and only ones that clearly apply; none is fine. Answer with one JSON object and nothing else:
{"items": [{"kind": "card" or "tool", "name": "<a name exactly as in the catalog>"}]}

## Skill cards (name: when it applies)
$cards

## Tools (name: what it does)
$tools
