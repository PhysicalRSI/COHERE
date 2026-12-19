# Robot backends

COHERE runs one owner-locked session per configured robot. [RobotBackend](backend.py) defines the device boundary. Its reference implementation, `HTTPBackend`, uses authenticated loopback HTTP. The controller, device drivers and operator controls are supplied by the integrator.

The CLI and Fleet use HTTPBackend. Each in-process AgentSession can also receive its own RobotBackend. A tool's dry run or a read-only camera call can query the configured device.

## Controller settings

Set `COHERE_BACKENDS_FILE` to the absolute path of a private JSON object keyed by robot name. Each entry supplies a loopback HTTP `url` with an explicit port, an absolute `token_file` path, an `arm` model (`piper`, `piper_x` or `arx_x5`), a `geometry` object and optional `audio` capability. Keep this file and tokens outside version control. Each worker receives one entry via `COHERE_BACKEND_JSON` and a name binding via `COHERE_ROBOT`.

### Device geometry

Use the device's existing geometry in metres. [RobotGeometry](geometry.py) consumes these read-only values from the backend entry. Transform matrices have three or four rows of four numbers, a right-handed orthonormal rotation and a translation in the last column. A fourth row must be `[0,0,0,1]`.

| Field under `geometry` | Required information |
| --- | --- |
| `arm_bases.left`, `arm_bases.right` | Transforms from each arm base to the world frame. |
| `table.z_m`, `table.box` | World table height and workspace bounds `[[xmin,xmax],[ymin,ymax],[zmin,zmax]]`. The table lies inside the vertical interval. |
| `cameras.cam_left_wrist`, `cameras.cam_right_wrist` | For each mounted camera, provide `tcp_from_camera` from optical frame to TCP and a positive `radius_m` enclosing the housing around its optical origin. Optional `body_boxes_m` lists pairs of lower and upper xyz corners in optical coordinates for visual self-filtering. Use explicit `null` for an absent camera. |
| `cameras.cam_head.world_from_camera` | Optical-to-world transform for head-camera projection. Required when using that view in 3D. |

Each image uses its device-supplied `cameras.live.<camera>.intrinsics` fields `fx`, `fy`, `cx`, `cy`, `width`, `height` and optional `dist_coeffs`. Without intrinsics or a known pose, the view cannot provide world points. Missing or invalid workspace geometry blocks session startup. Workspace and floor checks use the configured bounds and link spheres. Optional visual meshes come from `COHERE_MESH_DIR` using filenames in the arm model's `source` field.

After verifying the controller's independent limits, collision checks and stop behavior, use `python -m robot session start <name> "<instruction>"` for a live session. Inspect it with `python -m robot status --robot <name>` and close it with `python -m robot session stop --robot <name>`.

Session shutdown succeeds when the backend acknowledges session end and stop, a final `GET /state` returns `session: null` or the same session ID with `state: "ended"`, and the external daemon exits. Missing confirmation or a missing live daemon produces a nonzero CLI exit status. An emergency stop reports the immediate `stop_sent` acknowledgement separately from `cleanup_ok` and `session_ended`. Check all results before starting further work.

## Device contract

The adapter must support concurrent calls to `request(method, path, body=None, timeout=None, raw=False)`. Return a JSON object, or bytes when `raw=True`. Raise `RobotError(status, message, code, detail)` on transport failure or refusal. The HTTP implementation reads `error`, `code` and optional `detail` from non-success responses. Use English messages and stable codes such as `COLLISION_RISK` and `CONTACT`.

| Endpoint | Required behavior |
| --- | --- |
| `GET /state` | Report `protocol: 2`, `connected`, `phase`, `busy`, `tracking`, `contract.motion_enabled`, session identity, `tcp`, joint feedback and `observed_at`. For each side, provide `tcp.<side>.xyz_m`, `rot6` (first two rotation columns), `grip`, and six radians in `state.<side>_arm_joint_state`. |
| `POST /session`, `POST /heartbeat` | Start or end an exclusive session using `owner` and `action`. Return `state.session` with `id`, `owner` and `state`. Enforce ownership, heartbeat expiry and takeover on the device. |
| `POST /target` | Validate `owner`, monotonic `command_seq`, `command_id`, `mode: "eef"` and `arms`. Each target uses an arm-base pose `[x, y, z, qw, qx, qy, qz]` in metres and an optional gripper opening from 0 to 1. Report refusals in `last_target.<side>` and protective stops in `guard.<side>`. |
| `POST /stop`, `POST /reset` | Stop by owner and command sequence. A reset requires path validation and a fresh `last_reset` report with `started_at` and `success`. Reject stale owners with HTTP 409. |
| `GET /ik`, `POST /ik`, `POST /fk` | Read joint bounds `lower` and `upper`. Solve `{arm,tcp,seeds,grips}` to `{ok,q}` or `{ok:false,code,error}`. Return `{tcp}` for `{arm,q}`. All three are read-only. |
| `GET /preview` | Send repeated binary entries of one index byte, a big-endian 32-bit length and image bytes. Indices 0–2 are head, left wrist and right wrist JPEGs. Requested depth uses 4–6 for aligned millimetre PNG16 and full-resolution JPEGs use 7–9. See [frame parsing](daemon.py) and [RGB-D projection](rgbd.py). |
| `GET /camera/depth/<cam>` | Return a 16-bit grayscale PNG in millimetres, with zero for invalid pixels. Required for `observe-depth`, direct read-only depth capture, and a requested depth image missing from the preview bundle. |
| Optional `POST /audio` | An enabled backend accepts a bounded `duration_s` and optional `background`, or a `clip_id` for retrieval. Return `clip_id`, `started_at`, `sample_rate_hz`, `frames` and, when ready, `wav_base64` for mono PCM16 at 48 kHz. Scope clips to the session. |

The normalized `tcp.<side>.grip` value ranges from 0 closed to 1 open. If absent, the adapter also accepts the first value in `state.<side>_ee_joint_state` on that scale. Missing or invalid openings remain unknown and block session startup, motion planning and path checks. A gripper command needs valid feedback to settle.

### RGB-D synchronization

Set `cameras.live.<camera>.has_depth` in `GET /state` for cameras that provide aligned depth. Use one clock in seconds for the arm timestamp `observed_at` and the camera timestamps `captured_at` and `depth_captured_at`. Alternatively, include a PNG `tEXt` chunk named `frame` before `IDAT` with a JSON object containing `captured_at` on that same clock and `sha256` of the corresponding JPEG bytes. The daemon compares that timestamp to `observed_at` and verifies the JPEG digest. It rejects stale or mismatched depth and wrist depth captured while the arm is moving.

### Motion protection

The stop command needs only the selected robot's authorized loopback transport and token. Ordinary moves require workspace and floor checks. Explicit contact probes require `contract.contact_guard: true` and backend contact detection. The daemon stops the session on persistent feedback lag or an unconfirmed target. On takeover it sends no further motion. Device-side protections remain essential.

For another in-process transport, subclass `RobotBackend` and implement `request`. Supply the same arm and geometry fields in the backend settings and pass the instance to `AgentSession(name, backend=adapter, token_file=path)`. The token protects the local session API.
