# SDK adapters

This package exposes independent Python clients for chat and closed-set decisions. The agent orchestrator uses its own CLI backends, configured in [coevolve/config.json](../coevolve/config.json).

`get_model` selects an adapter directly. `for_system` reads a role from [systems.json](systems.json) or a JSON file selected by `COHERE_SYSTEMS_CONFIG`. Each mapping supplies an adapter, model and optional constructor options.

| Adapter | API | Credential |
| --- | --- | --- |
| DeepSeek | `chat`, `chat_json` | `DEEPSEEK_API_KEY` |
| Gemini | `decide`, `yes_no`, `choose`, `score` | `GEMINI_API_KEY` |

Set credentials in the environment or in a private file selected by `COHERE_KEYS_FILE`. The fallback file is `~/.config/cohere/keys.env`. Direct connections are the default. Set a proxy explicitly for an individual client or use `COHERE_GEMINI_PROXY` for Gemini. The `list` command shows only the adapter and model for each configured role. Client descriptions report whether a proxy is configured.

`chat_json` validates the schema before sending a request and checks each response with `jsonschema`. Keep referenced definitions in the same schema document. Remote schemas are never fetched.

Check the installed CLI with `python -m model_adapters --help`. Calls to real providers require authorization to send the selected inputs.
