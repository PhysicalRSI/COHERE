<h1 align="center">COHERE</h1>
<h3 align="center">Scaling Unattended Evolution of Robot-Use Agents in the Real World</h3>

<p align="center">
  <a href="https://hydrofoooil.github.io/">Ting&nbsp;Mao</a><sup>1,2</sup> &nbsp;
  Bin&nbsp;Qiu<sup>2,3</sup> &nbsp;
  <a href="https://cyanhaze.github.io/">Kai&nbsp;Cheng</a><sup>1,2</sup> &nbsp;
  <a href="https://shihao1895.github.io/">Hao&nbsp;Shi</a><sup>2,4</sup><br>
  Yiming&nbsp;Meng<sup>2,5</sup> &nbsp;
  <a href="https://yanming03.github.io/">Yanming&nbsp;Shao</a><sup>2,4,*</sup> &nbsp;
  <a href="https://yaomarkmu.github.io/">Yao&nbsp;Mu</a><sup>5</sup> &nbsp;
  <a href="http://luoping.me/">Ping&nbsp;Luo</a><sup>2,4,†</sup>
</p>

<p align="center">
  <sup>1</sup>Zhejiang University &nbsp; <sup>2</sup>Kinetix AI &nbsp; <sup>3</sup>Southeast University<br>
  <sup>4</sup>The University of Hong Kong &nbsp; <sup>5</sup>Shanghai Jiao Tong University<br>
  <sup>*</sup> Project Lead &nbsp; <sup>†</sup> Corresponding Author
</p>

<p align="center">
  <a href="https://hydrofoooil.github.io/COHERE/"><img src="assets/buttons/project-page.svg" alt="Project Page"></a>&nbsp;
  <a href="https://hydrofoooil.github.io/COHERE/#demos"><img src="assets/buttons/robot-demos.svg" alt="Robot Demos"></a>&nbsp;
  <a id="arxiv" href="https://arxiv.org/abs/2612.27471"><img src="assets/buttons/arxiv.svg" alt="arXiv"></a>&nbsp;
  <a href="#citation"><img src="assets/buttons/bibtex.svg" alt="BibTeX"></a>
</p>

![Five bimanual robots working in parallel beneath a growing cloud of shared skills and tools.](assets/teaser.png)

**What can a robot learn while setting up its next task?** COHERE (**Co**-evolving **H**ierarchical **E**xecute–**Re**set Agents) turns both scene preparation and task execution into practice. Agents distill their experience into written skills and executable tools that other robots can reuse without retraining the underlying models.

In our [real-world study](https://hydrofoooil.github.io/COHERE/#abstract), five bimanual robots ran for **over 200 robot-hours without a human scene reset**. The [demonstrations](https://hydrofoooil.github.io/COHERE/#demos) show the handoff from setup to execution.

## How COHERE works

![The Resetter and Executor share a System 1 operator on each robot. In parallel, the Writer and Reviewer update the fleet's shared library.](assets/pipeline.png)

1. **Reset and execute.** Two System 2 planners take turns directing the same System 1 operator. The Resetter prepares the scene and later judges the outcome. The Executor directs the task. System 1 queues actions and reports observations, including partial progress.
2. **Reflect in the background.** A Writer reads episode traces and proposes changes to skill cards and Python tools. A separate Reviewer can accept, defer or reject individual changes while the robots continue working.
3. **Share across robots.** Each robot has its own Git working tree. Fleet validates the combined tool catalog before updating the shared branch. Other robots can retrieve the new skills and tools in subsequent episodes.

This repository contains the agent runtime, the library evolution workflow, seed tools and a reference HTTP adapter. The study's task sets, learned libraries, recordings and hardware drivers are outside this release.

## Quick start

Use Linux with Python 3.11, Git, Bash and [bubblewrap](https://github.com/containers/bubblewrap). Enable unprivileged user namespaces for the sandbox. From the repository root, install the dependencies.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

You can explore the tool catalog and create libraries **without a robot, model account or task file**.

```sh
python -c "from tool_server.mcp_server import discover_skills; print(sorted(discover_skills(strict=True)))"
```

```text
['gripper', 'move_to_pose', 'reset', 'touch']
```

### Single robot

```sh
python -m coevolve new
python -m coevolve stats --exp run1
```

Look under `runs/run1-*/` for the initial `skills/` and `tools/` directories and their Git history. A new library reports `no episodes`.

### Fleet

```sh
ROBOT_IDS=alpha,beta
python -m coevolve fleet new --robots "$ROBOT_IDS"
python -m coevolve fleet stats --exp fleet1
```

The Fleet has one shared `main` branch and a working tree for each ID under `robots/`. The short names `run1` and `fleet1` refer to the first libraries in a fresh checkout. For later runs, use the names printed by `new`.

## Robot experiments

**The commands below can move physical hardware.** Start a session only after checking the workspace, controller limits and independent stop mechanism. Keep physical stop controls available.

<details>
<summary><b>Configure a controller and run one episode</b></summary>

1. Connect the [RobotBackend HTTP adapter](robot/README.md) to a compatible controller on loopback. Set `COHERE_BACKENDS_FILE` to the absolute path of your private configuration, including device geometry.
2. Authenticate the [model backends](coevolve/README.md#configuration) you intend to use. The default is Codex. Model calls can incur charges. Review which services may receive observations and logs.
3. Set `TASK_FILE` to the path of a JSON file following the [task schema](task.schema.json). Map each selected device ID to a nonempty list of instructions. Task numbering starts at one for each device.
4. Start a [session](robot/README.md#device-geometry) for each selected device. Use the same IDs in your controller settings, task file and experiment.

**Single robot.** Set `RUN` to the experiment name and `ROBOT` to the device ID.

```sh
python -m coevolve run --exp "$RUN" --robot "$ROBOT" --tasks "$TASK_FILE" --episodes 1
```

**Fleet.** Set `FLEET` to the Fleet name and `ROBOT_IDS` to the comma-separated IDs to run. Omitting `--robots` selects the entire Fleet. An explicitly empty selection is invalid.

```sh
python -m coevolve fleet run --exp "$FLEET" --robots "$ROBOT_IDS" --tasks "$TASK_FILE" --episodes 1
```

The Fleet launcher prints each worker's process ID and log path. Workers continue after the launcher exits. Check their logs and the device state. When work is complete, run `python -m robot session stop --robot "$ROBOT"` for each device and verify the stop result on its controller.

</details>

## Code guide

| Component | Entry points |
| --- | --- |
| Agent prompts | [Six example prompts](coevolve/prompts/coevolve) · [How COHERE assembles prompts](prompts.svg) |
| Planning and execution | [Roles and handoffs](coevolve/README.md#roles-and-messages) · [Message bus](coevolve/bus.py) |
| Library evolution | [Writer and Reviewer](coevolve/writer.py) · [Recommender](coevolve/recommend.py) · [Fleet](coevolve/README.md#fleet) |
| Tool use | [MCP server and queue](tool_server/README.md) · [Writing tools](tools/tools.md#part-1b-writing-tools) |
| Hardware and perception | [Device contract](robot/README.md#device-contract) · [RGB-D projection](robot/rgbd.py) |
| Model access | [Agent backends](coevolve/README.md#configuration) · [Standalone SDK adapters](model_adapters/README.md) |

Keep `runs/`, `.runtime/`, credentials and controller settings private. Local records can contain camera frames, messages, generated code and Git history.

## Citation

If you use COHERE in your research, please cite our [paper](https://arxiv.org/abs/2612.27471).

```bibtex
@misc{mao2026cohere,
  title = {Scaling Unattended Evolution of {Robot-Use} Agents in the Real World},
  author = {Mao, Ting and Qiu, Bin and Cheng, Kai and Shi, Hao and Meng, Yiming and Shao, Yanming and Mu, Yao and Luo, Ping},
  year = {2026},
  eprint = {2612.27471},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.27471}
}
```

## Acknowledgments and licensing

COHERE is available under the [MIT License](LICENSE).

Our visualization routines build on [Making RUA Fast](https://github.com/fast-rua/making-rua-fast). See the [third-party notices](THIRD_PARTY.md) for attribution, applicable licenses, and hardware model provenance.
