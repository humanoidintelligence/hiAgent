# Agents

[English](agents.md) | [简体中文](agents.zh-CN.md) · [Architecture](architecture.md) · [API reference](api.md) · [Custom agent](custom-agent.md) · [README](../README.md)

An *agent* is how a model reaches tools. An agent is a **self-contained folder**
on the [common harness environment](architecture.md#the-common-harness-environment) —
a prompt and a tool selection, with its own loop when it needs one. It runs on
whichever harness holds the loop and reaches the robot over MCP.

```bash
hiagent agents            # list every registered agent: backends, wired/stub, required tools
hiagent preflight         # check this machine is ready (deps, backend credentials); changes nothing
```

## Supported agents

Agents sort loosely by how the model reaches tools — the three kinds below. This
grouping (sometimes labelled A/B/C) is a sketch for the reader, not a taxonomy
the code enforces: the registry stores no category, `run()` dispatches on
capability (whether an agent exposes `run_episode`), and a new agent needs no
kind.

| How the model acts | Built-in | Loop |
|---|---|---|
| one tool call per step | `tool_calls`, `rpent`, `gpt_as_policy`, `uni_robot_agent`, `openeta`\*, `roborsi`\*, `zetta`\* | a tool loop |
| a Python cell per step | `code_writes`, `cap_x`, `pyrua_lean`, `hexashell`, `fast_rua` | the shared turn pump |
| a shell + persistent workspace | `shell_runs`, `roboharness` | the shared turn pump |

The agents past the first in each row are **ported recipes** — an external
robot-use project's prompt and control pattern on hiAgent's own engine, each a
self-contained copy following `rpent`, not a dependency or a subprocess.
`uni_robot_agent` (uni-robot-agent's Clean baseline), `pyrua_lean`, `hexashell`
and `fast_rua` (the PyRUA-Lean → HexaShell → Fast-RUA cell lineage, sharing
hiAgent's cell engine) and `roboharness` (RoboHarness's workspace recipe) run
end-to-end offline. The three marked \* are registered as **stubs**
(`wired=False`): the engine and prompt run offline, but a faithful run waits on
hi-stack gaps — tool-name alignment and heavy perception servers for `openeta`
(stage-2) and `roborsi`, and an in-execution critic/interrupt hook for `zetta`
(its RPent-lineage base recipe is present; the evolution layer that defines it is
not). `hiagent agents` prints each agent's wired/stub state.

Two kinds of project are deliberately **not** agents here. PyRUA-REAL is a
two-role (Researcher + Engineer) multi-agent RSI loop; it waits on a multi-agent
method hiAgent does not have yet. Policy/VLA models that emit actions directly —
pear (JSON action deltas) and Show-Harness (discrete action tokens) — are not "a model reaching tools"; they belong in the
hiVLA / hiBench lane (served behind `predict_actions`, evaluated as solvers), the
same call made for any released policy checkpoint. OpenETA's ETA0 `main`
(open-weight 27B) writes one action per turn in its reply rather than a numeric
chunk; its endpoint is served by [hiLLM](https://github.com/humanoidintelligence/hiLLM) and a hiAgent recipe for it is planned.

- **One tool call per step — `tool_calls`.** The model drives the robot by
  calling **MCP tools** (`describe_robot`, `get_observation`, `send_actions`,
  perception) one at a time, with no action-vector contract. This is the native
  form of an agent on the hi stack once the body and perception are MCP servers.
  Two agents ship:
  - `tool_calls` (`agents/tool_calls/`): `ToolCallsAgent` with a general,
    recipe-agnostic default prompt (call the attached tools until `finish`).
  - `rpent` (`agents/rpent/`): the same engine with RPent's discover-first
    prompt, kept as its own self-contained copy.
  - `gpt_as_policy` (`agents/gpt_as_policy/`): the VLA-proposal closed loop. The
    model observes, asks hiVLA's `predict_actions` for one action chunk, vets it,
    then executes it over hiRobot's `send_actions` or asks again — the model is
    the policy that gates a VLA's output. Its own copy of the engine; pair it with
    a hiVLA server through `hiagent.tools.hivla`.

  Because these are discover-first, they use whatever action modes `describe_robot`
  reports. On a LIBERO robot that serves `move_to_pose`, they drive it in absolute
  `cartesian` (not native `cartesian_delta`), which changes step budget and
  comparability; see "Action mode on LIBERO" in [custom-agent.md](custom-agent.md).
- **A Python cell per step — `code_writes`.** The model writes a Python cell per
  step; the cell runs in a confined kernel (`agents/code_writes/`, `sandbox/`)
  and its `robot` proxy routes calls through the task's `Bridge`. Two agents ship:
  - `code_writes` (`agents/code_writes/`): a general cell-writing default prompt.
  - `cap_x` (`agents/cap_x/`): the same engine with a Code-as-Policies prompt —
    each step writes a Python cell that composes robot and perception primitives,
    discovering the body at runtime rather than hard-coding cameras or an action
    layout. Its own copy of the engine. (The base CaP recipe only; CaP-Agent0's
    vision diff / skill distillation / ensemble are deferred.)
- **A shell + workspace — `shell_runs`.** The model works in a persistent
  workspace with `shell` / `read_file` / `write_file` / `edit_file`, accumulating
  `skills/` and `memory/` across runs (`agents/shell_runs/`).

## One folder per agent

Each agent is a self-contained folder under `hiagent/agents/`: the implementation
`agent_<name>.py` and its default prompt `prompt_<name>.txt` live together, so you
read an agent's two halves in one place.

```
agents/
├── _registry.py          # AgentSpec / register / get_agent / list_agents / build_agent
├── _loop.py              # the shared turn pump (the code-driven agents)
├── tool_calls/
│   ├── agent_tool_calls.py
│   └── prompt_tool_calls.txt
├── rpent/
│   ├── agent_rpent.py    # its own copy of the engine; does not import tool_calls
│   └── prompt_rpent.txt
├── code_writes/
│   ├── agent_code_writes.py
│   └── prompt_code_writes.txt
├── cap_x/
│   ├── agent_cap_x.py    # its own copy of the cell engine; does not import code_writes
│   └── prompt_cap_x.txt
├── gpt_as_policy/
│   ├── agent_gpt_as_policy.py  # its own copy of the tool-call engine; does not import rpent
│   └── prompt_gpt_as_policy.txt
└── shell_runs/
    ├── agent_shell_runs.py
    └── prompt_shell_runs.txt
```

Each `agent_<name>.py` loads its default prompt with
`resources.files(__package__).joinpath("prompt_<name>.txt").read_text()`, so a
caller who passes no prompt gets the one packaged beside the code.

## The registry

Agents register in `hiagent.agents`. Each is an `AgentSpec`:

```python
from hiagent.agents import list_agents, build_agent, get_agent

for spec in list_agents():
    print(spec.name, spec.wired, spec.description)

spec = get_agent("rpent")             # -> AgentSpec
agent = build_agent("rpent", backend)  # construct the agent object
```

`AgentSpec` records the `name`, the `backends` it can run on, a lazy `build`
function, a one-line `description`, and `wired` — whether it is wired end-to-end.
There is no category field: the registry does not classify agents. Builders are
lazy (imported on first use) so importing the registry stays cheap and free of
the optional model/MCP dependencies.

Two more fields say what the caller must supply:

- `tools`: the tool names the agent needs from the caller, as published MCP
  names (hiRobot's `describe_robot` / `get_observation` / `send_actions` /
  `hold`, hiVLA's `predict_actions`). Tools the agent brings itself (`finish`,
  `python`, the shell and file tools) are not listed. hiAgent declares the names
  only; it does not import hiRobot or hiVLA to check them.
- `tools_via`: how those tools reach the agent. `"tools"` hands them to the
  model as host tools it calls directly (the tool-call agents). `"bridge"`
  serves them through an `McpBridge`, which backs the `robot` object in a Python
  cell or workspace (the cell and shell agents).

| Agent | `tools` | `tools_via` |
|---|---|---|
| `rpent`, `openeta`, `roborsi`, `zetta` | `describe_robot`, `get_observation`, `send_actions` | `tools` |
| `gpt_as_policy` | the three above + `predict_actions` | `tools` |
| `uni_robot_agent` | the three above + `hold` | `tools` |
| `code_writes`, `cap_x`, `pyrua_lean`, `hexashell`, `fast_rua` | `describe_robot`, `get_observation`, `send_actions` | `bridge` |
| `tool_calls` | none | `tools` |
| `shell_runs`, `roboharness` | none | `bridge` |

`missing_tools(name, available)` returns the declared names absent from
`available`; `check_tools(name, available)` raises `ValueError` listing the
missing and the available names. `hiagent.bench.run_on_robot` calls
`check_tools` with the tools it actually serves before the model runs, so
asking for, say, `categories=("observe",)` with `rpent` fails up front instead
of mid-episode. `hiagent agents` prints each agent's `tools(<tools_via>)=...`.

## The tool-call engine

`agents/tool_calls/agent_tool_calls.py` holds `ToolCallsAgent`: an agent that
drives a robot through MCP host tools in a plain tool-call loop until the model
calls `finish` or a budget runs out. It is recipe-agnostic — a concrete agent is
this class plus a prompt. The `tool_calls` agent is it with a general default
prompt; `rpent` reuses the same engine with RPent's discover-first prompt, kept
as a self-contained copy in its own folder rather than importing this one.

The one mechanism it adds over a bare loop is `LatestObservation`:
`get_observation` returns camera images in its result, and the holder captures
them so a later perception call can refer to an image by `camera:<name>` or
`image:<index>` instead of copying bytes. Any MCP perception tool gets this for
free.

## Writing an agent: the `rpent` worked example

`rpent` is RPent's control *recipe* ported onto hiAgent's engine — not RPent's
code. The loop, tool scheduling, retries and cancellation are hiAgent's (the
shared turn pump plus the backend), so there is no `rpent` dependency, no
`mcp<2` pin, and no subprocess. Its folder keeps its own copy of the tool-call
engine (`RpentAgent`) rather than importing `tool_calls`, so the folder reads top
to bottom on its own. What distinguishes the agent is the prompt
(`prompt_rpent.txt`):

```python
from hiagent.agents.rpent import build

agent = build(backend)   # RpentAgent with the discover-first prompt
```

The prompt is **discover-first**: it names only MCP tools and tells the model to
read the body from `describe_robot` at runtime, never assuming camera names,
observation keys or an action layout. The caller supplies the actual MCP tools
through `run(..., tools=[...])`; `finish` is added by the agent.

To add a new agent, make a folder with its `agent_<name>.py` and
`prompt_<name>.txt`, then register an `AgentSpec` whose `build` returns the agent
object. Copy the engine (as `rpent` does) or reuse `ToolCallsAgent` — both are
fine; the folder is the unit.

The earlier subprocess wrapping of RPent — where RPent ran as an external harness
in its own venv — is kept on the `rpent-subprocess-baseline` branch as a fidelity
reference, not on `main`.
