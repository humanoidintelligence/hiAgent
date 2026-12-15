# Writing your own agent

[English](custom-agent.md) | [简体中文](custom-agent.zh-CN.md) · [Agents](agents.md) · [Architecture](architecture.md) · [API reference](api.md) · [README](../README.md)

How to write an agent in your own package, debug it, point it at a real robot, and score it on a
benchmark — **without editing hiAgent's source**. The worked recipe is
[`examples/custom_agent_eval/`](../examples/custom_agent_eval/).

The whole loop is five steps: install, write, debug offline, connect to a robot, evaluate.

## 0. Install

Each sibling tool is its own process, reached over MCP/HTTP, so each can have its own environment:

```bash
pip install 'hiagent[claude,openai,mcp]'   # hiAgent with the model + MCP extras you need
hiagent preflight --json                # check deps and backend credentials; changes nothing
```

`hirobot`, `hitool` and `hivla` run their own MCP servers; see each project's docs. For evaluation
you also install `hibench` and `hiagent[bench]` (step 5).

## 1. Write the agent

An agent is a prompt and a tool selection on the shared harness ([Agents](agents.md)). Two ways:

**Reuse a built-in harness with your own prompt and tools.** Point an `AgentSpec` at a built-in
builder (`tool_calls`, `code_writes`, `shell_runs`):

```python
from hiagent.agents import AgentSpec

PROMPT = "You control a robot by calling the provided MCP tools one at a time. ..."

def _build(backend, prompt=None, config=None, tools=(), agent_id="my_agent"):
    from hiagent.agents.tool_calls import build
    return build(backend, prompt=prompt or PROMPT, config=config, tools=tools, agent_id=agent_id)

SPEC = AgentSpec(name="my_agent", build=_build,
                 backends=("api", "claude", "codex", "echo"),
                 description="my tool-calling agent", wired=True, tools=())
```

**Or write a genuinely new agent.** Give `build` a function returning an object that exposes

```python
run_episode(context, bridge=None, *, limits, cancel, workspace, tools) -> dict
```

It owns its own tool-call loop and returns a summary dict (`answer`, `stop_reason`, `usage`,
`events`, …). The built-in agents under `src/hiagent/agents/` are the reference.

`AgentSpec` fields: `name`, `build`, `backends` (names it can run on, or `("*",)`), `description`,
`wired`, `tools` (MCP tool names the caller must provide, checked before the model runs), and
`tools_via` (`"tools"` = the model calls them directly; `"bridge"` = they back the `robot` proxy in
a code agent's cell).

## 2. Register it — no fork

hiAgent resolves an agent name three ways, in order: a **built-in**, a **`hiagent.agents` entry
point**, then a **`pkg.module:object` path** (see `get_agent` in
`src/hiagent/agents/_registry.py`). Both external forms take an `AgentSpec` or a zero-arg callable
returning one. A built-in name always wins; an external agent may not shadow one.

**Entry point** (installed packages, referred to by name). In *your* package's `pyproject.toml`:

```toml
[project.entry-points."hiagent.agents"]
my_agent = "mypkg.my_agent:SPEC"
```

After `pip install -e .`, `hiagent agents --all` lists it (plain `hiagent agents` shows built-ins
only, since listing externals imports their packages).

**Path** (local, quick, no packaging): refer to it directly as `mypkg.my_agent:SPEC` wherever an
agent name is accepted — `hiagent run --agent …`, and hiBench's `-p agent=…`.

## 3. Debug offline with `echo`

```bash
hiagent run --agent mypkg.my_agent:SPEC --task "pick up the cup" --backend echo --json
```

`echo` is a stand-in backend that finishes at once — no model, no robot — so you exercise
registry → build → loop before spending tokens. Flags: `--backend` (default `echo`), `--prompt`
(override the system prompt), `--mcp URL` (step 4), `--max-calls` / `--wall-clock-s` (budgets),
`--json`. Exit code is `0` when the run completes, `2` for a bad argument or an MCP connection that
fails. The `--json` output includes `config_hash` and `run_spec` (step 6).

## 4. Connect to a robot (sim or real)

Start a hiRobot / hiTool / hiVLA MCP server, then run with a real backend and `--mcp`:

```bash
hiagent run --agent mypkg.my_agent:SPEC --task "pick up the cup" \
    --backend claude --mcp http://127.0.0.1:8000/mcp
```

`connect_mcp(url)` supplies the robot and perception tools; reset is never among them, so an
evaluator stays in charge of the episode. Credentials come from the environment, never the command
line:

- `claude`: `ANTHROPIC_API_KEY`, or `ANTHROPIC_AUTH_TOKEN` + `ANTHROPIC_BASE_URL` for a gateway.
- `api` (OpenAI-compatible, e.g. a self-served vLLM or Qwen): set `base_url` / `base_url_env` on the
  agent's backend config and the key named by `api_key_env` (default `OPENAI_API_KEY`). A per-run
  `extra_headers` (api) or the SDK `default_headers` (claude) lets a gateway add its own headers.

For the real-robot checklist (hiRobot G1 over MCP), see the hiRobot documentation.

## 5. Evaluate on hiBench

Evaluation is initiated from hiAgent; hiBench owns the episode loop, seeds, budget and scoring.
`hiagent serve` runs the agent, and `hibench run` scores a suite against it over HTTP (remote
policy/env split):

```bash
pip install "hiagent[bench]"      # adds hirobot[mcp] from PyPI; the core has no hibench dependency
pip install "hibench[libero]"      # hibench from PyPI + the suite's dependencies
hibench setup libero               # fetch LIBERO and its assets; see hiBench docs/benchmarks/libero.md
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/path/to/libero/config

AGENT="mypkg.my_agent:SPEC" BACKEND=claude SUITE=libero_spatial TASKS=0 TRIALS=1 \
    ./examples/custom_agent_eval/eval.sh
```

`eval.sh` wraps [`examples/benchmark/hibench_libero.sh`](../examples/benchmark/hibench_libero.sh): it starts
`hiagent serve`, waits for it, then runs
`hibench run <suite> --policy examples/benchmark/hibench_policy.py:HiAgentPolicy -p agent=… -p backend=… -p
endpoint=…`. `-p agent=` takes the same three forms as `--agent`; hiBench passes it through to serve
unchanged. To fan a suite across GPUs, use [`examples/benchmark/launch.py`](../examples/benchmark/).

The score is hiBench's referee verdict. The agent's self-report is recorded alongside but does not
count.

**Action mode on LIBERO (comparability).** A discover-first agent (`rpent`, `openeta`, `roborsi`,
`zetta`, `uni_robot_agent`, `gpt_as_policy`) reads the body from `describe_robot` and uses whatever
action modes it is served. On a LIBERO robot that exposes `move_to_pose` (hiBench's absolute-pose
`cartesian` mode), these agents drive it in absolute `cartesian`, not LIBERO's native
`cartesian_delta` — and each `move_to_pose` tick sends one `CARTESIAN` action, costing one step of the
LIBERO budget. Results from a run that used it are **not directly comparable** to delta-only runs.
hiBench records this: each episode's `action_modes` and the result file's top-level union list a
`move_to_pose` run as `"cartesian"` (hiBench prints `action modes: …` at the end of `hibench run`),
so a run's modes are visible after the fact. hiAgent itself emits no action-mode record — this lives
entirely in hiBench's results. To keep a run comparable to older delta-only numbers, the body must not
serve `move_to_pose` (an hiRobot/hiBench-side choice; hiAgent has no per-agent switch to suppress a
served mode).

## 6. Run identity: `config_hash` and `run_spec`

Every `RunResult` carries a deterministic `config_hash` (and `run_spec` with `agent`, `model`,
`hiagent_version`, `config_hash`). It fingerprints the agent name, prompt and tool interface — the
things that change the model's input distribution. hiBench uses it to decide whether two runs may be
merged or resumed; a changed prompt or tool description yields a different hash. See
`src/hiagent/runspec.py`.

## Training

Not done here. Training is orchestrated by hiTrain, which depends on hiAgent (not the reverse), so
the recipe will live in `examples/distill_decider/` and `import hitrain` when hiTrain has code —
never in `src/hiagent`.
