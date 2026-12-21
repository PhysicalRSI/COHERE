# Robot tools

## Part 1a: Using the tools

### Sessions and coordinates

A run binds to one robot through `COHERE_ROBOT`. Calls naming another robot fail. Outside a run, specify the configured robot name or leave it out when exactly one session is active. The tools attach to an existing session.

A TCP pose has seven components `[x, y, z, qw, qx, qy, qz]`. Positions use metres in the selected arm's base frame. Orientations use unit quaternions. A relative translation uses forward, left and up. These correspond to base X, Y and Z in the base frame and TCP Z, X and Y in the tool frame. Roll, pitch and yaw are right-handed rotations in degrees about these axes, applied in that order.

### Motion interfaces

| Tool | Arguments and result |
| --- | --- |
| `move_to_pose` | Select `arm` and `mode`. Absolute mode accepts either `pose` or `xyz`. Relative mode requires `frame` and a nonzero translation or rotation. Optional `free` searches orientations using the backend's path checks. |
| `gripper` | Set the selected arm's absolute `opening` from 0 closed to 1 open. The result can include a stall flag and the measured residual. |
| `touch` | Translate by a nonzero `xyz` in the given `frame` at limited speed. An explicit contact stop sets `contact` to true. Failure to settle alone produces `NOT_SETTLED`. |
| `reset` | Request a reset of both arms to the joint origin with their grippers open. This can release held objects. The session stays open. |

The default reference is the commanded pose. The `measured` reference uses the current measured pose. Absolute `xyz` preserves the reference orientation unless `top_down` is set. With `top_down`, yaw is about base Z. The tools enforce displacement and rotation bounds. The backend remains responsible for physical limits and stop behavior.

### Queue and reports

MCP motion calls return `queued`, a queue summary and any available `planned_end`. The identifier acknowledges admission. Completion arrives in a separate report containing the outcome, measured state, hook results and any dropped actions. The queue processes one action at a time. A failed action drops the waiting items.

Call `queue` without arguments for the running and waiting items, active hooks and planned poses. A false `planned_end_exact` indicates an uncertain endpoint. The `actions` array accepts entries with `tool` and `args`. `replace_from` replaces a waiting suffix. `flush` drops waiting items. `stop` also requests cancellation of the current motion. Neither accepts new actions in the same request. `emergency_stop` requests a device stop and ends the session.

### Observation and perception

`status` reports session and action state. `observe` returns camera images and supports an optional single-camera crop. `observe_depth` renders a depth preview. `geometry` returns base transforms, gripper dimensions and a table-plane estimate from the current depth image. `measure_3d` returns coordinates for pixels, a region or HSV components. `preview_grasp` renders a candidate pose on a camera image and in available 3D views. `reachable` evaluates candidate paths without executing them. A backend with audio support can expose `listen` for bounded microphone measurements.

The queue accepts `hook_add` with a unique `name` and either `kind=hsv_3d` with `hsv_range`, or `kind=tool` with a perception tool name and optional `args`. Use `return_image` for one rendered image from a custom hook. `hook_remove` accepts a name or `*`. Hooks read the observation captured at the end of the action. An unavailable hook has its own status.

### Python and command line

Tool modules expose `SPEC` and `run`. Inspect parameters with `python -m tools.move_to_pose --spec`. A Python call with `dry_run=True` computes a plan without sending motion. During a run, Python and CLI motion calls share the MCP action queue. A blocking call returns its terminal result. A supported `wait=False` call returns the queue receipt.

For a blocking call in a run, `timeout_s` or `--timeout` limits the caller's wait, including queue admission. The default queue wait is 600 seconds. A `TIMEOUT` result includes the queue ID if admission was acknowledged. The action may still be pending or running. The queue continues tracking it and sends its terminal report. Check the queue before retrying. The reset tool also uses its timeout for device completion.

A Python result includes `ok`, `error_code`, `error`, and available fields such as `target`, `measured_after`, `achieved` and `action`. MCP exposes the failure flag as `isError`. A queue report carries the action's own success or failure.

| Code group | Meaning |
| --- | --- |
| `INVALID_ARGS`, `NO_SESSION`, `ARM_BUSY` | Invalid input, missing session or busy controller |
| `IK_REJECTED`, `TARGET_JUMP`, `COLLISION_RISK`, `FENCE`, `GRIPPER_FLOOR` | A motion check failed |
| `OSCILLATION`, `CONTACT`, `NOT_SETTLED` | Protective stop or unmet settling criteria |
| `NO_DEPTH`, `DEPTH_UNAVAILABLE`, `DEPTH_INVALID`, `STALE`, `GEOMETRY_UNAVAILABLE` | Missing, invalid or outdated depth or geometry data |
| `AUDIO_UNAVAILABLE`, `AUDIO_BUSY`, `AUDIO_EXPIRED` | Microphone or clip unavailable |
| `TAKEN_OVER`, `SESSION_ENDED` | Control authority ended. Issue no further robot calls. |
| `CANCELLED`, `TIMEOUT`, `DAEMON_ERROR` | Cancellation, uncertain completion or backend error |

## Part 1b: Writing tools

### Registration and schemas

Use a module at `tools/<name>.py` or package at `tools/<name>/__init__.py`. Keep imports free of side effects. Names beginning with an underscore are reserved for helpers. Each tool exports a callable `run` and a `SPEC` dictionary with `name`, `version`, `description`, `moves_robot` and an object JSON Schema in `params`. Keep the name identical to the module name. Required parameters must appear in `properties`.

Declare motion with `moves_robot=True`. Use the shared motion interfaces to enforce session binding, cancellation and protection checks. Implement a side-effect-free dry run for queue planning. Return a JSON-compatible dictionary and preserve structured error codes. The MCP server manages waiting and planning internally.

A perception function can declare `frames`, `obs`, `arms` or `geometry` for injected context. It can accept a Python `return_images` switch and return an `image` or an `images` mapping. MCP exposes the switch as `return_image`. Keep post-motion hooks read-only and bounded.

### Tool discovery

Registration checks the module name, metadata, callable signature and both the original and published schemas. The MCP and hook schemas preserve shared definitions and cross-field rules such as `oneOf`. Declare each accepted argument in `properties`. Give each optional input a Python default, including inputs required only in some `oneOf` or `anyOf` branches. Keep constraints on caller inputs independent of runtime-managed arguments such as `wait` and `dry_run`.

The `lookup` tool indexes skill cards, tool descriptions and manual sections. In Part 2, use one third-level heading per tool with its module name as the first word. The writer and Fleet merge that section together with the tool.

## Part 2: Evolved tools

This section is reserved for tools accepted into the experiment library.
