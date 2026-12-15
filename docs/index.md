# hiAgent: A Unified Modular Framework for Robot Agents

**English** | [简体中文](./index.zh-CN.md) · [GitHub](https://github.com/humanoidintelligence/hiAgent)

hiAgent is a **unified, modular framework for robot agents**. It is the umbrella layer that
turns the hi stack into agents you can define, run and swap: it holds the loop, a
workspace and a sandbox, hands a model one task, and drives it to the end — much
as `transformers` puts many pretrained models behind one library. Everything the
model acts through — robots, whole-body control, VLA models, perception and
grasping — is a tool reached over [MCP](https://modelcontextprotocol.io), served
by the hi lower-level frameworks. hiAgent itself knows no robot and no model.

![hiAgent architecture: one run() call takes a task, tools, a workspace and limits and returns a RunResult; inside are the backend, agent and workspace layers, with robots, tools and VLA models reached over MCP.](../assets/architecture.png)

> [!WARNING]
> **Status — early development.** APIs are unstable and subject to change. The
> harness core and the wired agents are built and tested offline; real model
> backends and live scoring are handed off.

## Install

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

## Quick start

List the registered agents, then run one task to the end:

```bash
hiagent agents                                   # agents, with backends, required tools and wired/stub
hiagent run --agent tool_calls --task "pick up the cup" --backend echo
```

`hiagent run` drives one task offline on the `echo` backend (no model, no robot),
or against real tools with `--mcp <url>` and a real backend. From Python:

```python
from hiagent.run import run

result = run(task, agent=agent, backend="echo", tools=tools, workspace=ws)
print(result.answer, result.stop_reason, result.usage)
```

`run()` validates the backend and dispatches to the agent's `run_episode`, which
owns its tool-call loop: `tool_calls` and `rpent` call MCP tools directly,
`code_writes` and `shell_runs` reach the robot through the cell or shell they
write. A `RunHandle` can cancel a run from another thread.

## Pages

| Page | What is in it |
| --- | --- |
| [Architecture](architecture.md) | The `run()` entry point, the backend and agent layers, the MCP tool rules, the workspace and the sandbox |
| [Agents](agents.md) | Every registered agent, its backends and the tools the caller must provide |
| [API reference](api.md) | Every call with its failure modes, configs and the CLI |
| [Writing your own agent](custom-agent.md) | Write an agent, register it, debug it offline and run it to evaluation |
