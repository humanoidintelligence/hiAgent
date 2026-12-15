# 👋 hiAgent: A Unified Modular Framework for Robot Agents

<div align="center">

**Author:** [The Humanoid Intelligence Team](https://humanoidintelligence.github.io)

[OpenMOSS Group](https://openmoss.ai) / [Shanghai Innovation Institute](https://www.sii.edu.cn/) / [Fudan University](https://www.fudan.edu.cn/en/)

**English** | [简体中文](./README.zh-CN.md) · **Docs:** [Architecture](docs/architecture.md) · [Agents](docs/agents.md) · [API reference](docs/api.md) · **PyPI:** [hiagent](https://pypi.org/project/hiagent/)

**Companions:** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiWBC](https://github.com/humanoidintelligence/hiWBC) · [hiVLA](https://github.com/humanoidintelligence/hiVLA) · [hiTool](https://github.com/humanoidintelligence/hiTool) · [hiLLM](https://github.com/humanoidintelligence/hiLLM) · [hiUI](https://github.com/humanoidintelligence/hiUI)

<!-- agents-gallery:start -->

<table>
<tr><td align="center"><a href="docs/agents.md"><img src="assets/agents/cap_x.png" width="100" alt="hiAgent"></a><br><sub>CaP-X</sub></td><td align="center"><a href="docs/agents.md"><img src="assets/agents/gpt_as_policy.png" width="100" alt="OpenAI / GPT-as-Policy"></a><br><sub>GPT-as-Policy</sub></td><td align="center"><a href="docs/agents.md"><img src="assets/agents/rpent.png" width="100" alt="RLinf / RPent"></a><br><sub>RPent</sub></td><td align="center"><a href="docs/agents.md"><img src="assets/agents/pyrua_lean.png" width="100" alt="DAGroup-PKU / PyRUA-Lean"></a><br><sub>PyRUA-Lean</sub></td><td align="center"><a href="docs/agents.md"><img src="assets/agents/hexashell.png" width="100" alt="HexaFuture / HexaShell"></a><br><sub>HexaShell</sub></td><td align="center"><a href="docs/agents.md"><img src="assets/agents/fast_rua.png" width="100" alt="roboterax / Fast-RUA"></a><br><sub>Fast-RUA</sub></td></tr>
<tr><td align="center"><a href="docs/agents.md"><img src="assets/agents/openeta.png" width="100" alt="OpenMOSS / OpenETA"></a><br><sub>OpenETA</sub></td><td align="center"><a href="docs/agents.md"><img src="assets/agents/uni_robot_agent.png" width="100" alt="Open-RUA / uni-robot-agent"></a><br><sub>uni-robot-agent</sub></td><td align="center"><a href="docs/agents.md"><img src="assets/agents/roboharness.png" width="100" alt="roboharness-lab / RoboHarness"></a><br><sub>RoboHarness</sub></td><td align="center"><a href="docs/agents.md"><img src="assets/agents/roborsi.png" width="100" alt="SenseNova-RoboRSI"></a><br><sub>RoboRSI</sub></td><td align="center"><a href="docs/agents.md"><img src="assets/agents/zetta.png" width="100" alt="Zetta-Embodiment"></a><br><sub>Zetta</sub></td><td align="center"><a href="docs/agents.md"><img src="assets/agents/more.png" width="100" alt="See all agents"></a><br><sub>See all →</sub></td></tr>
</table>

<!-- agents-gallery:end -->

</div>

<!-- toc -->

<details>
<summary><b>Contents</b></summary>

- [Introduction](#introduction)
- [Architecture](#architecture)
- [Unified interface](#unified-interface)
- [Supported backends and MCP services](#supported-backends-and-mcp-services)
- [Supported agents](#supported-agents)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Next steps](#next-steps)
- [Contact](#contact)
- [Citation](#citation)
- [License](#license)

</details>

<!-- /toc -->

## Introduction

hiAgent is a **unified, modular framework for robot agents**. It is the umbrella layer that
turns the hi stack into agents you can define, run and swap: it holds the loop, a
workspace and a sandbox, hands a model one task, and drives it to the end — much
as `transformers` puts many pretrained models behind one library. Everything the
model acts through — robots, whole-body control, VLA models, perception and
grasping — is a tool reached over [MCP](https://modelcontextprotocol.io), served
by the hi lower-level frameworks ([hiRobot](https://github.com/humanoidintelligence/hiRobot),
[hiWBC](https://github.com/humanoidintelligence/hiWBC),
[hiVLA](https://github.com/humanoidintelligence/hiVLA),
[hiTool](https://github.com/humanoidintelligence/hiTool)). hiAgent itself knows
no robot and no model.

Robot agents arrive in many forms: some only call tools one at a time, some
write a cell of Python per step, some run as a full coding agent in a shell. Each
usually ships its own loop, its own model plumbing and its own idea of a
workspace, so comparing two of them, or running one on a different model, means
rewriting glue. hiAgent standardizes that glue:

- **One framework, many agents**: `run(task, agent, backend, tools, workspace,
  limits)` runs any agent to the end and returns the answer, why it stopped and
  what it used. The same tools and backend go to every agent, so you can compare
  agents on one model, or one agent across models.
- **The `transformers` single-file philosophy**: each agent is a self-contained
  folder — a prompt, an `AgentSpec` and its own loop when it needs one. Adding an
  agent is a new folder, not an edit to the core, and `run()` dispatches on what
  the agent can do, not a fixed category.
- **Decoupled submodules, focused on the pipeline**: the harness and the model
  are separate, swappable layers (an external CLI like Claude Code or Codex, or
  hiAgent's own loop; Claude, GPT, DeepSeek or `echo`). The whole hi stack —
  perception, VLA models, whole-body control, robots — forms one robot-execution
  data pipeline whose every stage is a swappable MCP tool hiAgent connects to and
  never imports; hiAgent only orchestrates the pipeline, implementing no stage of
  it. Robot commands cross hiRobot's `SafetyGate` on every call.
- **Humanoids, not just arms**: through hiRobot the same agent drives a humanoid
  or an arm, in simulation or on real hardware, whatever the vendor SDK
  underneath — the agent code does not change.

> [!WARNING]
> **Status — early development.** APIs are unstable and subject to change. The
> harness core and the wired agents are built and tested offline; real
> model backends and live scoring are handed off.

## Architecture

![hiAgent architecture. A caller passes a task, a list of tools, a workspace and limits through one run(task, agent, backend, tools, workspace, limits) call and gets back a RunResult (answer, stop reason, usage) and a stream of events; the run can be cancelled from another thread, and the backend argument selects the model and harness below. Inside the dashed hiAgent container are three stacked layers that mirror the src/hiagent/ tree, joined top to bottom by two-headed arrows. Top, backends — what a run drives — in two rows: model (claude over the Messages API, gpt over the OpenAI API, deepseek, echo for tests) over harness (claude_code via the Claude Code SDK, codex via its app-server, deepseek_harness via dsh over ACP, echo as a test loop). Middle, the core, drawn with a thick teal border: agents, eight example boxes in two rows of four — cap_x (code as policies), rpent (a tool call, discover-first), gpt_as_policy (a tool call that vets a VLA action chunk), openeta (a tool call, discover-first), then pyrua_lean (program-as-policy, a Python cell), hexashell (a Python cell per step), fast_rua (a Python cell per step) and roboharness (robot as a code project, a workspace) — each glossed by how the model reaches tools; the caption says an agent is a prompt plus a tool selection and that dispatch is by capability, not by kind, with a note that these forms are examples, not fixed tiers — nothing in the code keys off a kind, and the full catalogue of 14 agents is in hiagent agents / docs/agents.md — and that adding one is a folder plus a prompt plus an AgentSpec. The agent layer reads up to the backends it drives and down to the workspace layer it uses. Bottom, workspace — the shared environment every agent gets — five module boxes: run.py, memory, tools, skills, and sandbox. Below the container, over MCP (any number of servers, chosen by the caller; hiAgent imports none of them): hiRobot's optional MCP server (robot tools by kind: observe, act, skills, episode; safety checks stay in hiRobot) in front of real robots and simulators; hiTool (read-only model tools such as segment with SAM3 and detect_grasps, one process per model) in front of model workers; hiVLA (vla: hand the robot to a VLA model for a closed-loop run; preview mode returns one chunk and does not move) in front of VLA model servers; and any other server.](assets/architecture.png)

A caller hands hiAgent one task and a list of tools; the harness drives the model
until the task ends, then returns the answer, why it stopped and what it used. An
agent is a **model plus a harness**, two layers chosen independently: the harness
holds the loop, the model is the chat model it drives. hiAgent's job is the
**common environment** around whichever harness holds the loop — one `run()`
contract, a workspace, host tools, tools over MCP and a sandbox — so an agent on
top is a self-contained folder: a prompt and a tool selection. The entry point, the two layers, the MCP tool rules, the
workspace and the sandbox are in [docs/architecture.md](docs/architecture.md).

## Unified interface

An agent, a model backend and a set of tools are three independent choices — a
name, a name and a URL — so swapping any one leaves the other two untouched.
These are the interface points; see [docs/api.md](docs/api.md) for the full
contract and [docs/architecture.md](docs/architecture.md) for the layers.

| interface point | what it selects or does |
|---|---|
| `run(task, agent, backend, tools, workspace, limits)` | runs an agent to the end, returns a `RunResult` (answer, stop reason, usage) |
| `agent=` name (`get_agent` / `build_agent`) | which agent — `"rpent"`, `"tool_calls"`, … (`hiagent agents` lists them) |
| `backend=` name (`create_backend`) | which model — `"claude"`, `"api"`, `"codex"`, `"echo"` |
| `connect_mcp(url)` — `hitool.connect` / `hivla.connect`, or hiRobot's server | attaches a service's tools over MCP; the `tools` you pass to `run` |
| `hiagent agents` · `hiagent preflight` · `hiagent serve` | list agents · check this host can run · serve an episode over HTTP for remote eval |

## Supported backends and MCP services

- **Model backends** (`backend=`, built by `create_backend`): `claude` (Anthropic Messages API, `hiagent[claude]`), `api` (any OpenAI-compatible endpoint — OpenAI, DashScope / 百炼 Qwen, local vLLM / sglang, or the robot-LLM endpoints [hiLLM](https://github.com/humanoidintelligence/hiLLM) serves; `hiagent[openai]`), `codex` (GPT via the Codex CLI app-server), `echo` (a Python function, for tests). *Status:* `api` is end-to-end on Qwen over LIBERO; the rest are covered by the offline suite, with the `claude` gateway path exercised.
- **MCP services** an agent drives (hiAgent imports none; it connects over MCP, `hiagent[mcp]`): [hiRobot](https://github.com/humanoidintelligence/hiRobot) (robot actuation by category — observe, act, skills, episode — safety checks stay in hiRobot), [hiTool](https://github.com/humanoidintelligence/hiTool) (read-only perception and planning, e.g. `segment`, `detect_grasps`; `:8765/mcp`), [hiVLA](https://github.com/humanoidintelligence/hiVLA) (`predict_actions`, one VLA chunk for the agent to vet; `:8766/mcp`). *Status:* hiRobot used in the remote LIBERO eval; hiTool and hiVLA have connectors with offline tests.
- **Agents**: fourteen in the registry, all running on every backend; `hiagent agents` lists each with its wired/stub state. The catalogue, grouped by how the model acts, is in [Supported agents](#supported-agents) below.

## Supported agents

Twelve agents ship wired and run on every backend; two more (`roborsi`, `zetta`)
are registered as stubs — folder, prompt and engine are present and run offline,
but a faithful run waits on hi-stack gaps noted below. Each is a self-contained
folder under `hiagent/agents/` — an `agent_<name>.py` and a `prompt_<name>.txt` —
and `hiagent agents` lists what is registered with its wired/stub state. The
table sorts them by how the model reaches tools; this is a reader's sketch, not a
taxonomy the code enforces, since `run()` dispatches on capability and a new
agent needs no row.

| How the model acts | Built-in agents |
|---|---|
| one tool call per step (incl. a VLA vetting an action chunk) | `tool_calls`, `rpent`, `gpt_as_policy`, `uni_robot_agent` (uni-robot-agent), `openeta` (OpenETA), `roborsi` (SenseNova-RoboRSI)\*, `zetta` (Zetta-Embodiment)\* |
| a Python cell per step, run in a confined kernel | `code_writes`, `cap_x`, `pyrua_lean` (PyRUA-Lean), `hexashell` (HexaShell), `fast_rua` (Fast-RUA) |
| a shell and a persistent workspace | `shell_runs`, `roboharness` (RoboHarness) |

\* Registered as a stub: the engine and prompt run offline, but a faithful run
needs capabilities the hi stack does not have yet — tool-name alignment and heavy
perception servers for `roborsi`, and an in-execution critic hook for `zetta`.

`rpent` is the worked example of a ported recipe; every agent above is its own
self-contained folder on the same engine, differing only in prompt and tool
selection. The three cell recipes (`pyrua_lean`, `hexashell`, `fast_rua`) are the
PyRUA-Lean → HexaShell → Fast-RUA lineage and share hiAgent's cell engine. Two
kinds of project are deliberately *not* agents here: PyRUA-REAL (a two-role
multi-agent RSI loop) waits on a multi-agent method hiAgent does not have, and
policy models that emit numeric action chunks (pear, Show-Harness) belong in
the hiVLA / hiBench lane, not as agents. OpenETA's ETA0, which writes one action
per turn in its reply, is served by [hiLLM](https://github.com/humanoidintelligence/hiLLM); a hiAgent recipe for it is planned. The agents, the registry and
how to write one are in [docs/agents.md](docs/agents.md).

## Repository structure

<details>
<summary><b>Show the tree</b></summary>

```
hiAgent/
├── src/hiagent/
│   ├── cli.py               # `hiagent agents`
│   ├── run.py               # run(task, agent, backend, ...) -> RunResult; RunHandle (cross-thread cancel)
│   ├── workspace.py         # Workspace: TASK.md, AGENTS.md, skills/, memory/, runs/<episode>/ (skills+memory persist)
│   ├── types.py             # Observation, Action, Feedback, Usage, EpisodeContext, AgentError, ...
│   ├── agents/              # the agent registry (AgentSpec); one self-contained folder per agent
│   │   ├── __init__.py      # the registrations; `import hiagent.agents` wires every agent up
│   │   ├── _registry.py     # registry machinery: AgentSpec, register / get_agent / build_agent / list_agents
│   │   ├── _loop.py         # the turn pump shared by every agent
│   │   ├── tool_calls/      # agent_tool_calls.py (ToolCallsAgent, drive a robot through MCP tools) + prompt_tool_calls.txt
│   │   ├── rpent/           # agent_rpent.py (RpentAgent, self-contained engine copy) + prompt_rpent.txt (discover-first)
│   │   ├── code_writes/     # agent_code_writes.py (CodeWritesAgent, a Python cell per step) + prompt_code_writes.txt
│   │   ├── cap_x/           # agent_cap_x.py (CapXAgent, Code-as-Policies; own cell-engine copy) + prompt_cap_x.txt
│   │   ├── gpt_as_policy/   # agent_gpt_as_policy.py (GptAsPolicyAgent, vet a VLA chunk; own tool-call-engine copy) + prompt_gpt_as_policy.txt
│   │   └── shell_runs/      # agent_shell_runs.py (ShellRunsAgent, shell + persistent workspace + spawn_agent) + prompt_shell_runs.txt
│   ├── backends/
│   │   ├── model/           # chat-model backends hiAgent drives a turn at a time: claude, api (OpenAI-compatible), codex, echo
│   │   └── harness/         # harness-runtime interface for an external CLI that owns its loop (placeholder)
│   ├── sandbox/             # confined kernel for code_writes cells: host, worker (subprocess), confine, guards, wire
│   └── tools/               # base.py: HostTool; mcp.py: generic MCP connector (connect_mcp); hitool.py / hivla.py: hiTool's and hiVLA's tools; builtin/: finish, ask_operator, spawn_agent, python (cell), shell/read/write/edit
├── tests/                   # pytest suite; model, MCP and robot are faked or scripted (echo), no network
├── examples/                # copy-and-run scripts, loaded by path, not installed: benchmark/ (hiBench glue + LIBERO eval), custom_agent_eval/
├── docs/                    # public docs (architecture, agents, api), English + 简体中文
├── assets/                  # README images
└── pyproject.toml
```

</details>

## Quick start

**Setup.** hiAgent has no required dependencies; the extras (`claude`, `openai`,
`mcp`) add a model backend and the MCP client. Install everything, check the host,
and run the offline suite:

```bash
pip install hiagent        # core harness; add extras as needed, e.g. 'hiagent[claude,openai,mcp]' or 'hiagent[bench]'
hiagent preflight          # check dependencies, credentials and (with --mcp) a server; changes nothing
```

From source (to develop, or to run the offline test suite):

```bash
git clone https://github.com/humanoidintelligence/hiAgent.git && cd hiAgent
pip install -e '.[dev]'
pytest                     # the whole loop, offline: no model, no robot, no network
```

The core install is self-contained. The `[dev]` and `[bench]` extras also install
[`hirobot[mcp]`](https://pypi.org/project/hirobot/) from PyPI.

**List the agents.**

```bash
hiagent agents            # the registered agents, with backends, required tools and wired/stub
```

**Call the harness from Python.**

```python
from hiagent.run import run

result = run(task, agent=agent, backend="echo", tools=tools, workspace=ws)
print(result.answer, result.stop_reason, result.usage)
```

`run()` validates the backend and dispatches to the agent's `run_episode`, which
owns its tool-call loop: `tool_calls` and `rpent` call MCP tools directly,
`code_writes` and `shell_runs` reach the robot through the cell or shell they
write. A `RunHandle` can cancel a run from another thread.

## Next steps

| To | Read |
|---|---|
| See the interface: `run`, `RunResult`, `Workspace` and the data types | [API reference](docs/api.md) |
| Understand the harness: entry point, layers, MCP rules, sandbox | [Architecture](docs/architecture.md) |
| Pick an agent, or write one | [Agents](docs/agents.md) |

## Contact

- [Peng Li](https://artpli.github.io): pengli.ds [at] gmail.com
- [Xipeng Qiu](https://xpqiu.github.io): xpqiu [at] fudan.edu.cn

## Citation

If you use hiAgent in your research, please cite it:

```bibtex
@misc{hiagent,
  title  = {hiAgent: A Unified Modular Framework for Robot Agents},
  author = {Li, Peng and Zhang, Yifei and Qiu, Xipeng},
  year   = {2026},
  url    = {https://github.com/humanoidintelligence/hiAgent}
}
```

## License

[Apache License 2.0](LICENSE). See [LICENSE](LICENSE) for the full terms.
