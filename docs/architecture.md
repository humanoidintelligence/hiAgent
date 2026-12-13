# hiAgent architecture

[English](architecture.md) | [简体中文](architecture.zh-CN.md) · [Agents](agents.md) · [API reference](api.md) · [Custom agent](custom-agent.md) · [README](../README.md)

An agent is a **model plus a harness**. hiAgent's job is the common environment
wrapped around whichever harness holds the loop — one `run()` contract, a
workspace, tools over MCP and a sandbox — so that an agent on top is a self-contained folder: a prompt and a tool selection.
This page walks the pieces in the order a run touches them. For the public Python
types, see the [API reference](api.md); for how an agent plugs in, see
[agents](agents.md).

![hiAgent architecture](../assets/architecture.png)

## The one entry point

A caller hands hiAgent a task, a list of tools, a workspace and limits, and gets
back a `RunResult` — the answer, why it stopped, and what it used (requests,
tokens, latency, cost):

```python
result = run(task, agent=agent, backend="echo", tools=tools, workspace=ws)
```

`run()` is in `hiagent.run`. It validates the backend, hands off to the agent's
`run_episode`, and runs the loop to the end. A `RunHandle` passed in can cancel
the run from another thread between policy calls. hiAgent knows no robot and no model; the
task and the tools carry the world in.

## Two layers: harness and model

An agent splits into two layers, chosen independently.

The **harness** holds the loop. It is swappable: an external CLI harness that
owns its own loop (Claude Code, Codex, a DeepSeek harness over ACP), or one you
write yourself. The **model** is the chat model a harness drives (Claude, GPT,
DeepSeek, `echo` for tests). A harness drives a model one turn at a time; the two
are not peers, and swapping the model never touches the harness.

> **How the code expresses this today.** In the current implementation the
> loop-holding layer is a **backend**, and hiAgent drives the model a turn at a
> time rather than handing the loop to an external process:
>
> | Backend | What it calls |
> |---|---|
> | `claude` | Anthropic Messages API |
> | `codex` | the Codex app-server (shell, web and MCP turned off) |
> | `echo` | a scripted stand-in for tests — no model, no network |
> | `api` | any OpenAI-compatible endpoint (OpenAI, DashScope / Qwen, local vLLM / sglang) |
>
> These are grouped under `OWN_LOOP_BACKENDS = ("api", "claude", "codex",
> "echo")`. The diagram's "harness layer" is the more general design: an external
> harness that owns its own loop, or a custom one, plugs in at this same layer.
> The external-harness lane (the earlier subprocess wrapping of RPent) is kept on
> the `rpent-subprocess-baseline` branch as a fidelity reference.

## The common harness environment

Whichever harness holds the loop, hiAgent wraps it in one shared environment:

- the `run()` contract (one task in, a `RunResult` out);
- a [workspace](#workspace-the-state-that-persists) — `TASK.md`, `AGENTS.md`,
  `skills/`, `memory/`, `runs/`;
- [host tools](#host-tools) — `finish`, `ask_operator`, `spawn_agent`, and
  `python` / `shell` for the code-running agents;
- [tools over MCP](#tools-over-mcp-the-body-stays-in-hirobot);
- a [sandbox](#sandbox-graded-and-honestly-reported) for the code-running agents.

Because that environment is shared, an agent on top is a **self-contained folder** — a prompt
and a tool selection, with its own loop when it needs one. See [agents](agents.md).

## Agent: how the model reaches tools

An agent is a self-contained folder on the shared environment — a prompt, an
`AgentSpec`, and its own loop when it needs one. It helps to sort agents loosely by
how the model reaches tools, but the code stores no category — the registry
records no kind and `run()` dispatches on capability (whether the agent exposes
`run_episode`), not on a label:

| How the model acts |
|---|
| `tool_calls` — one tool call per step (incl. a VLA vetting an action chunk) |
| `code_writes` — a Python cell per step, run in a confined kernel |
| `shell_runs` — a shell and a persistent workspace |

Every built-in (`tool_calls`, `rpent`, `code_writes`, `shell_runs`) exposes
`run_episode(...)` and runs a tool loop. Adding an agent is a new folder, not an
edit to the core. See [agents](agents.md) for the registry and for writing a new
agent.

## Tools over MCP: the body stays in hiRobot

hiAgent imports no robot and no model. Everything the model acts through is a tool
reached over [MCP](https://modelcontextprotocol.io), served by the hi lower-level
frameworks. The caller lists the servers; every backend gets the same list, so
there is one bill.

- **hiRobot** serves the body: `describe_robot`, `get_observation`,
  `send_actions` and the rest, grouped by kind (observe, act, skills, episode).
  Its `SafetyGate` checks every command. **Physical motion goes only through
  hiRobot** — even a code-running agent that imports hiRobot's own client against
  the same server still crosses the gate.
- **hiTool** serves perception and grasping (`segment` with SAM3, `detect_grasps`
  with AnyGrasp, depth, geometry): read-only, one process per model, never moves
  the robot.
- **hiVLA** works the same way as hiTool: `predict_actions` returns one action
  chunk without moving the robot, plus `describe_model` and `reset_session`. The
  agent closes the loop itself — reads an observation from hiRobot, then sends
  the chunk back through hiRobot's `send_actions`, under the same `SafetyGate`.

`hiagent.tools.mcp.connect_mcp(url, allow=...)` opens one streamable-HTTP client
to any MCP server and wraps its tools as host tools; `hiagent.tools.hitool`
builds on it. A model cannot copy image bytes, so it refers to an image of the
current observation by `camera:<name>` or `image:<index>`, which the tool
resolves to a data URI before the call.

## Host tools

Alongside the MCP tools, the harness adds a few of its own, from
`hiagent.hosttools`:

- `finish` — declare the outcome and a short summary and end the episode.
- `ask_operator` — ask the human a question when the task allows it.
- `spawn_agent` — start a sub-agent (a nested `run`).
- `python` (for `code_writes`) and `shell` / `read_file` / `write_file` /
  `edit_file` (for `shell_runs`) — the code-running agents' way to act, all
  confined to the workspace.

## Workspace: the state that persists

Each run carries a **workspace**: one directory with a fixed layout.

```
workspace/
  TASK.md            the task and success criteria (the caller writes it)
  AGENTS.md          the agent's instructions (a file form of the prompt)
  skills/            reusable code and skill docs      <- kept across episodes
  memory/            facts and attempt records         <- kept across episodes
  runs/<episode>/    this episode's logs, images, result.json
```

`skills/` and `memory/` persist across episodes (a *campaign*), so an agent can
improve itself (RSI); `runs/` is per episode. A plain tool-call agent can use a
throwaway workspace (`Workspace.temporary()`); the code-running agents use a
persistent one (`Workspace.create(root)`). The workspace is the one piece of
state hiAgent keeps while backends come and go around it.

## Sandbox: graded and honestly reported

An agent that only calls tools runs no code and needs no sandbox. The
code-running agents try a real kernel sandbox (Landlock + seccomp); where the
host cannot provide it, they degrade to a confined subprocess with resource
limits and a workspace-only filesystem. The run reports the layer that *actually took effect* (recorded in
`RunResult.summary`) rather than assuming confinement held. The sandbox exposes
no device or driver socket and no path out except the listed tools.

## Offline verification

A scripted `echo` backend plus fake MCP servers run the whole loop — every agent,
the workspace, the sandbox self-report — with no model, no robot and no
network. `pytest` exercises all of it, so the harness is testable in CI.
