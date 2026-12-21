# Third-party notices

The [MIT License](LICENSE) covers COHERE’s original work. Third-party materials retain their respective licenses.

## Visualization

Parts of [robot/viz.py](robot/viz.py) and [robot/_arm_visual.py](robot/_arm_visual.py) were adapted from [making-rua-fast](https://github.com/fast-rua/making-rua-fast/blob/1162e7deb6f377b42fee837567d9fdea63e5defd/robot/viz.py). COHERE changes the coordinate and camera interfaces, gripper geometry and rendering integration. The original project's [Apache License 2.0](third_party/Apache-2.0.txt) is included.

## Robot geometry

The model files contain kinematic chains, tool-frame transforms and collision primitives fitted to the links. The source URDF descriptions and mesh files are not distributed here. The SHA-256 values below identify the URDF inputs, including their original line endings.

| Model | Source description | URDF SHA-256 |
| --- | --- | --- |
| [ARX X5](robot/collision_arx_x5.json) | [arx5-sdk, models/X5.urdf](https://github.com/real-stanford/arx5-sdk/blob/36eabcb618c2668dfdff228b18b30507fde71784/models/X5.urdf) | `b74c5fcf81901767fad33906852ae3400fad739270bd004653110577be11a08d` |
| [Piper](robot/collision_piper.json) | `agilex-arm-gravity-compensation` · `piper_description.urdf` | `b9d97dc075590b28da8c6726faf2e4d3f306c435026b5b1fa2be226ef8fdd805` |
| [Piper X](robot/collision_piper_x.json) | `agilex-arm-gravity-compensation` · `piper_x.urdf` | `9c5a9cd30125436596bcb897fe46cdf49550d2f1804d58b92033b36d36be16e1` |

The X5 description and source meshes match the linked revision of arx5-sdk. The [upstream MIT notice](third_party/arx5-sdk-MIT.txt) is included. The exact upstream revisions and redistribution terms for the two Piper descriptions remain unverified.

## Dependencies

Python packages, model CLIs, device drivers and optional visual meshes are supplied separately. Each retains its own license and applicable service terms.
