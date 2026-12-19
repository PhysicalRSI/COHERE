## Calling tools (Codex)

- Call every tool through your one function `cohere`: `cohere(name="<tool>", args={...})`. `name` is a catalog name (`mcp__tools__observe`, `Read`) or its last part when that is unique (`observe`, `phase_done`); a name outside the catalog is refused.
- The tool catalog comes in a developer message: the core tools with their full description and JSON schema, every other tool in one line (`- name — first sentence — params: names`). Before you first call a one-line tool, get its full description and schema: `cohere(name="describe", args={"names": ["<tool>", ...]})` (answered at once, runs nothing).
- [A, B] The catalog is fixed for each phase; what changed by the next phase comes as an `## Update` developer message.
- [S1] The catalog is fixed for an episode's goals, and anew for each later phase; what changed by then comes as an `## Update` developer message.
- In `exec`, `const r = await tools.cohere({name: "observe", args: {...}})` gives one string: the result's text, and each image (`observe`, `preview_grasp`, `Read` of a `.jpg` / `.png`, ...) as a line of its own, `data:image/...;base64,...`. To see the images: `for (const l of r.split("\n")) l.startsWith("data:image/") ? image(l) : text(l);`. `r.content` does not exist, and `text(r)` prints the images as base64 text.
