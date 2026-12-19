# COHERE tool server

Run `python -m tool_server.mcp_server` from the repository root for MCP over standard input and output. The server attaches to an existing [robot session](../robot/README.md). Tool discovery and [manual](../tools/tools.md) lookup work without a device.

## Request paths

- `mcp_server.py` validates each request against the current tool schema. It exposes session controls, RGB-D measurements, grasp previews, path checks and optional audio perception. Session closure reports whether the backend acknowledged both requests and whether the daemon exited.
- `registry.py` discovers and refreshes tool modules. It uses `schema.py` to check registration and derive MCP and hook schemas from each tool's `SPEC`. A malformed extension is reported on standard error and skipped during discovery. Strict library review rejects it.
- `action_queue.py` serializes motion per robot. A receipt gives the action ID and planned endpoint. The terminal report contains measured state, guard failures and post-motion hook results. A failure drops waiting actions. A queue stop also requests cancellation of the active action. Stop, flush and failure invalidate in-progress plans before admission.
- `lookup.py` ranks local skill cards, visible tools and manual sections with BM25. The registry refreshes when clients list or call tools. Clients can subscribe to tool-list changes. Fixed tool names take precedence.

## Configuration

| Variable | Purpose |
| --- | --- |
| `COHERE_ROBOT` | Bind requests to one configured robot. |
| `COHERE_TOOLS_ROOT` | Select the experiment root containing `tools/` and `skills/`. Defaults to the repository root. |
| `COHERE_TOOLS_ONLY`, `COHERE_TOOLS_HIDE` | Restrict the visible and callable names with comma-separated lists. |
| `COHERE_QUEUE_DIR` | Deliver reports to the orchestrator. Without a channel, reports accompany the next MCP result. |
| `COHERE_QUEUE_KEY` | Authenticate local Python and CLI calls to the run's queue. The orchestrator supplies this value. |

See the [tool manual](../tools/tools.md) for coordinate conventions, errors, hook inputs and extension checks. The server reads geometry from the configured backend. Missing camera transforms or projection data produce `GEOMETRY_UNAVAILABLE` for operations requiring them.
