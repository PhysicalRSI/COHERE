## Calling tools with AGY

Use `mcp_ctl_phase_done` to submit the result. The writer and reviewer have separate sandboxes and persistent home directories. Only the writer may change its copy of the library or install temporary packages there.

The CLI and its tools share access to the configured service endpoints and a read-only login file. The writer also has public web access. Leave the login file and account data to the CLI. Never inspect, copy, print or transmit them.
