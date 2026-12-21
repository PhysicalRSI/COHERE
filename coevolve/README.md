# COHERE experiments

An experiment owns its evolving library. The installed source tree supplies the initial tools, skill format, prompts and code shared across runs.

## Roles and messages

| Role | Responsibility | Supported backends |
| --- | --- | --- |
| A.s2 | Select a task, supervise setup and independently judge the outcome | Codex, Claude |
| B.s2 | Direct execution of the selected task | Codex, Claude |
| S1 | Operate the assigned device through the tool server | Codex, Claude |
| Writer | Propose reusable library changes in a working copy | Codex, Claude, AGY |
| Reviewer | Evaluate the proposed changes in isolation | Codex, Claude, AGY |
| Recommender | Suggest relevant entries from the active library | Codex, Claude |

A and B send text using `send_to_s1`. The first message opens a goal. Further messages update that same goal until S1 calls `done`. Queue reports and updates are ordered. Completion requires the pending actions and their reports to be settled.

The `done` response includes a status of `ok`, `partial` or `failed`. It accepts `progress`, `blocker` and `suggestion` strings up to 240 characters each. A partial result requires a nonempty progress field. S1 reports a goal outcome. A evaluates the assigned task independently.

A selects a task by its one-based number through `send_to_b`. The orchestrator gives B the full text. Each planning phase ends through `phase_done`. Judging includes a separate success or failure verdict. The [role templates](prompts/coevolve) and [backend manuals](manuals) provide the public instructions.

## Configuration

Make a private copy of [config.json](config.json) and pass it with `--config`. Supply the full document. Interpreter paths default to the current Python environment. Authenticate the selected services before starting a session and decide which services may receive observations and logs.

- **Codex** is the default for all roles. Install the local `codex` CLI with `app-server` support. A readable `$CODEX_HOME/models_cache.json` (normally `~/.codex/models_cache.json`) is required to prepare the tool catalog. The text-only recommender uses `recommender.codex_model`, then the Codex fallback (`--codex-model` or `codex.model`), then the first listed model.
- **Claude** uses the Claude Agent SDK. Configure the local CLI and its authentication separately.
- **AGY** uses `agy acp`. Writer and Reviewer have separate home directories. See [AGY permissions](manuals/agy.md) before enabling this backend.

`--backend` selects the two planners and S1. Use `--a-backend`, `--b-backend` and `--s1-backend` to override individual roles. Writer, Reviewer and Recommender each have their own backend flag.

### Model selection and expenses

`--system1` sets the S1 model and `--system2` sets both planners. They override the corresponding entries in `models`. Use `models.writer` and `models.reviewer` separately. Each role reads its own `effort` setting. AGY accepts a model override or `agy.model` and rejects effort configuration. Codex uses the role model if listed in its catalog. Otherwise it falls back to `--codex-model`, then `codex.model`, then the CLI default. Explicit Codex fallback and recommender models must be present in the catalog.

Only Claude supports dollar limits. Each `budget_usd` applies to its corresponding role or phase. A `run_budget_usd` requires Claude for every enabled role. COHERE checks the run budget between episodes, so a running episode can exceed it. Unknown costs are reported as unavailable. For mixed backends, check provider records for total spend.

## Skills, tools and review

`python -m coevolve new` initializes a local Git library under `runs/`. The [seed tools](../tools/tools.md) and [seed skill files](skills) are copied into this library. A run can also start from a previous run using `--from`.

S1 can search skill text, tool definitions and manual sections with `lookup`. The recommender uses the episode catalog and suggests up to five relevant entries when a goal or eligible tool result arrives. The seed alone has no extra candidates. Set `recommender` to `null` to disable automatic suggestions.

The writer reads local episode records and proposes changes to tools, cards and documentation. The framework validates tool registration and schemas before independent review. The reviewer can accept, reject or defer individual parts. Related files stay together. Accepted changes enter the active library at an episode boundary or normal shutdown. Use `python -m coevolve protect --help` to manage operator decisions about library changes.

Only the Writer can use temporary package installs in its working copy. For a new runtime dependency, install it in the configured tool interpreter for each worker before submitting the change. The registration check uses that environment. Temporary packages are excluded from review, execution and sharing.

## Fleet

`python -m coevolve fleet new --robots "$ROBOT_IDS"` creates a shared main branch and a Git worktree for each selected device. Use IDs beginning with an ASCII letter or digit and containing only ASCII letters, digits, underscores, dots and hyphens. Fleet IDs become Git branch names. Avoid `main`, `HEAD`, consecutive dots and the suffixes `.` and `.lock`. The workers synchronize the library at episode boundaries. Approved changes are merged back into the shared branch under a lock. Conflicts remain available for inspection in the local experiment records.

Passing `--robots` to `fleet run` selects a subset of the Fleet. Omitting it selects all members. A blank selection is rejected. Before updating the shared branch, Fleet checks the combined tool catalog when tool code has changed, including merges that Git resolved without a conflict.

If synchronization stops, inspect the affected working tree with `git status` and `git diff`. Review any local changes and commit only what you approve, or set the changes aside before resuming. Resolve an unfinished merge explicitly. A failed registration check leaves the shared branch unchanged and preserves the worker’s commits for repair.

Use `python -m coevolve fleet stats --exp "$FLEET"` for per-device results. Use `python -m coevolve stats --exp "$RUN"` for one run and `python -m coevolve profile --exp "$RUN"` for timing.

## Isolation and storage

Keep operator configuration, credentials, private logs and unrelated projects outside the repository. Run untrusted code in an isolated operating environment. Tool registration runs in a temporary workspace without network access. Codex and Claude use separate shell sandboxes for review and writing. The Writer can use a public web proxy. The Reviewer shell is offline.

AGY shares a sandbox between each CLI and its tools. Both roles can read their mounted login file and use the configured service proxy. The Writer can also request public web access. Treat the CLI and its tools as trusted with that account.

Local experiment logs can include observations and tool responses. Keep run directories and runtime data out of source control.
