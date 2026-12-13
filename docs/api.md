# hiAgent API reference

[English](api.md) | [简体中文](api.zh-CN.md) · [Architecture](architecture.md) · [Agents](agents.md) · [Custom agent](custom-agent.md) · [README](../README.md)

The public Python surface a caller uses to run a task. hiAgent knows no robot and
no model; the caller fills a task's observation/action contract and executes the
decisions it gets back. Nothing here imports a robot, simulator or model SDK.

> Status: early development. These signatures may change.

## Contents

- [`run`](#run) — run one task to the end
- [`RunResult`](#runresult) — what a run produced
- [`Limits`](#limits) — budgets for a run
- [`RunHandle`](#runhandle) — cancel from another thread
- [`backend_kind`](#backend_kind) — validate a backend name
- [`CodeTask`, `Bridge`](#codetask-and-bridge) — a task and its world seam
- [Data types](#data-types) — `EpisodeContext`, `Observation`, `ActionSpec`, `Decision`, `Feedback`, `Usage`, `AgentError`
- [`Workspace`](#workspace) — the per-run directory
- [Agents and tools](#agents-and-tools) — the registry and MCP connector

## `run`

```python
from hiagent.run import run, Limits

def run(task, *, agent, backend="echo", tools=(),
        workspace=None, limits=None, handle=None) -> RunResult
```

Run one task to the end on an own-loop backend and return a [`RunResult`](#runresult).

| Argument | Meaning |
|---|---|
| `task` | A [`CodeTask`](#codetask-and-bridge): a `context` and a `bridge` (or `None` when the robot is reached entirely over MCP). |
| `agent` | An agent object, e.g. from `hiagent.agents.build_agent(...)`. Every agent exposes `run_episode(...)`. |
| `backend` | Backend name; must be in `OWN_LOOP_BACKENDS = ("api", "claude", "codex", "echo")`. Selects the model/harness. |
| `tools` | Host tools passed through to the agent's `run_episode` (the MCP tools it drives). |
| `workspace` | An optional [`Workspace`](#workspace) for logs and persistence. |
| `limits` | A [`Limits`](#limits); the agent may stop sooner. |
| `handle` | A [`RunHandle`](#runhandle) to allow cancellation from another thread. |

Every agent owns its tool-call loop and exposes
`run_episode(context, bridge=None, ...)`; `run()` validates the backend and
dispatches to it. An agent without `run_episode` raises `TypeError`.

## `RunResult`

```python
@dataclass
class RunResult:
    answer: str                  # the agent's final public summary (its finish declaration)
    stop_reason: str             # "finished" | "budget_exhausted" | "cancelled" | an error code
    usage: Usage                 # tokens and requests spent
    latency_s: float             # wall-clock seconds
    cost_usd: float | None = None   # when the backend reports it
    steps: int = 0               # policy calls made
    events: list[dict] = ...     # structured log entries from the agent
    summary: dict = ...          # the agent's end_episode summary, when there is one
```

## `Limits`

```python
@dataclass
class Limits:
    max_policy_calls: int | None = None   # cap on act / tool-call rounds
    wall_clock_s: float | None = None      # wall-clock budget
```

`None` means no limit from hiAgent (the caller or the task may still cap).

## `RunHandle`

```python
from hiagent.run import new_handle

handle = new_handle()
# in another thread:
handle.cancel()
```

`cancel()` is safe from any thread: it sets the flag the loop checks between
policy calls and closes the agent's session so an in-flight `act` raises
promptly. Pass the handle to `run(..., handle=handle)`.

## `backend_kind`

```python
def backend_kind(backend: str) -> str   # "own_loop", or raises ValueError
```

Returns `"own_loop"` for a known backend and raises for an unknown one. Every
backend is own-loop now that agents are native; the function stays so callers
keep one vocabulary for "where the loop lives".

## `CodeTask` and `Bridge`

The unit of work `run` drives, and the seam to the task's world:

```python
@dataclass
class CodeTask:
    context: EpisodeContext
    bridge: Bridge | None
    episode_id: str = "run"

class Bridge:
    def observe(self) -> Observation: ...
    def call(self, name, args=(), kwargs=None) -> Any: ...  # run one named robot/tool function
    def done(self) -> bool: ...
```

A code agent (`code_writes`, `shell_runs`) *calls* robot and tool functions from
the cell or shell it writes, and hiAgent routes those through `Bridge.call`. For
the `tool_calls`/`rpent` engine the robot is reached through MCP `tools` instead,
and the bridge supplies only the task text (`observe`) and the episode-over check
(`done`); it may be omitted (`None`) when the robot is reached entirely over MCP.

## Data types

From `hiagent.types`:

- **`EpisodeContext`** — fixed facts about one episode: `action_spec`,
  `state_names`, `cameras`, `control_limit`, `max_policy_calls`,
  `replan_interval`.
- **`ActionSpec`** — what one native action vector means: `size`, `low`, `high`,
  `names`, `description`. `check(vector)` returns why a vector is invalid or
  `None`.
- **`Observation`** — one public observation: `instruction`, `images`
  (camera name → PNG/JPEG bytes), `state`, `step`.
- **`Decision`** — what `act` returns: `actions` (native vectors) or a
  `stop_reason`, a short `reason`, `usage`, and any `tool_calls` made before
  deciding. `.stop` is true when a stop reason is set.
- **`Feedback`** — what the caller reports after executing a decision:
  `executed_steps` (a prefix) and an optional `note`.
- **`Usage`** — `requests`, `input_tokens`, `output_tokens`,
  `cache_read_input_tokens`, `cache_creation_input_tokens`, `complete`. `None`
  means the backend did not report that value. `.add(other)` accumulates.
- **`AgentError`** — the agent could not produce a decision. `category` is
  `"infrastructure"` (transport, credentials, retries exhausted) or `"policy"`
  (the model refused or kept failing the contract); `code` is a short machine
  code.

## `Workspace`

From `hiagent.workspace`. One directory per run, the one piece of state hiAgent
keeps.

```python
from hiagent.workspace import Workspace

ws = Workspace.create("/path/to/ws", task="...", agents="...")  # persistent
ws = Workspace.temporary()                                        # throwaway
```

Layout: `TASK.md`, `AGENTS.md`, `skills/`, `memory/`, `runs/<episode>/`.
`skills/` and `memory/` persist across episodes (a campaign); `runs/` is per
episode. Useful members: `write_task` / `read_task`, `write_agents` /
`read_agents`, `skills_dir`, `memory_dir`, `run_dir(episode)`, `list_runs()`,
`write_result(episode, result)`, `has_campaign_state()`, `cleanup()`. A
`Workspace` is a context manager; exiting cleans up a temporary one.

## Agents and tools

- **The agent registry** — `hiagent.agents`: `list_agents()`,
  `get_agent(name)`, `build_agent(name, ...)`, and the `AgentSpec` dataclass.
  `AgentSpec.tools` names the MCP tools the caller must provide and
  `AgentSpec.tools_via` (`"tools"` or `"bridge"`) says how they reach the agent;
  `missing_tools(name, available)` lists the absent ones and
  `check_tools(name, available)` raises `ValueError` if any is missing.
  `hiagent.bench.run_on_robot` runs that check before the model starts.
  See [agents](agents.md#the-registry).
- **The MCP connector** — `hiagent.tools.mcp.connect_mcp(url, allow=None,
  timeout_s=300.0)` opens one streamable-HTTP client to any MCP server and
  returns `(client, tools)`; `allow` restricts which tool names are exposed.
  `hiagent.tools.hitool.connect(...)` builds on it for hiTool, and
  `hiagent.tools.hivla.connect(...)` for hiVLA (its `predict_actions` hands back
  one action chunk the `gpt_as_policy` agent vets). Requires
  `pip install 'hiagent[mcp]'`.
- **Host tools** — `hiagent.hosttools`: `finish`, `ask_operator`, `spawn_agent`,
  and `python` / `shell` / file tools for the code-running agents.
- **Default prompts** — each agent packages its default prompt beside its code as
  `agents/<name>/prompt_<name>.txt` and loads it when the caller passes none (see
  the `_default_prompt()` helper in each `agent_<name>.py`).
