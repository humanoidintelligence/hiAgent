# custom_agent_eval — your own agent, from offline smoke to hiBench score

A copy-and-edit recipe for the whole loop with a **custom agent you did not add to hiAgent's
source**: register it, smoke-test it offline, then score it on a hiBench suite. It shows the small
teaching path; for the production LIBERO scripts see [`examples/benchmark/`](../benchmark/)
(`hibench_libero.sh` single process, `launch.py` multi-GPU). The user-facing guide is
[`docs/custom-agent.md`](../../docs/custom-agent.md).

Files here:

- [`my_agent.py`](my_agent.py) — a minimal `AgentSpec` (`SPEC`) reusing the built-in tool-calling
  harness with a custom prompt. This stands in for your own package.
- [`eval.sh`](eval.sh) — the hiBench eval recipe, a thin wrapper over
  `examples/benchmark/hibench_libero.sh` that passes your agent by `pkg.module:object` path.

## 1. Register — nothing added to hiAgent

Two ways to reach a custom agent, no fork (see `get_agent` in
`src/hiagent/agents/_registry.py`):

- **By path** — `pkg.module:object` resolving to an `AgentSpec` (or a zero-arg callable returning
  one). Used directly below as `examples.custom_agent_eval.my_agent:SPEC`.
- **By entry point** — in *your* package's `pyproject.toml`:

  ```toml
  [project.entry-points."hiagent.agents"]
  my_agent = "mypkg.my_agent:SPEC"
  ```

  After `pip install -e .`, `hiagent agents --all` lists it and you can refer to it as `my_agent`.
  A built-in name always wins; an external agent may not shadow one.

## 2. Check readiness (changes nothing)

```bash
hiagent preflight --agent examples.custom_agent_eval.my_agent:SPEC --backend echo --json
```

Reports dependencies, backend credentials and (with `--mcp URL`) MCP reachability. Nothing runs.

## 3. Offline smoke with echo (no model, no robot)

```bash
hiagent run --agent examples.custom_agent_eval.my_agent:SPEC \
    --task "pick up the cup" --backend echo --json
```

`echo` is a stand-in backend that finishes at once, so this exercises registry → build → loop
without a model or a robot. The `--json` output carries `config_hash` and `run_spec` (see
`src/hiagent/runspec.py`): the fingerprint of agent + prompt + tool interface that hiBench uses to
decide whether two runs may be merged.

## 4. One real episode over MCP (optional)

Point at a running hiRobot / hiTool / hiVLA MCP server and a real backend:

```bash
hiagent run --agent examples.custom_agent_eval.my_agent:SPEC \
    --task "pick up the cup" --backend claude --mcp http://127.0.0.1:8000/mcp
```

Credentials come from the environment (`ANTHROPIC_API_KEY`, or `ANTHROPIC_AUTH_TOKEN` +
`ANTHROPIC_BASE_URL` for a gateway; for `api`, the agent's `api_key_env`). This is one episode, not
a scored suite — that is step 5.

## 5. Score on a hiBench suite

[`eval.sh`](eval.sh) wraps `examples/benchmark/hibench_libero.sh`, passing your agent by path. It starts
`hiagent serve`, then `hibench run` scores the suite against it (remote policy/env split). The
bench environment needs `hibench[<suite>]` and `hiagent[bench]`:

```bash
pip install -e ".[bench]"          # hirobot[mcp] (not on PyPI; see its docs); the core has no hibench dependency
pip install "hibench[libero]"      # hibench + the LIBERO suite (not on PyPI; see its docs)
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH=/path/to/libero/config

AGENT="examples.custom_agent_eval.my_agent:SPEC" BACKEND=claude \
    SUITE=libero_spatial TASKS=0 TRIALS=1 OUT_DIR=runs/my_agent \
    ./examples/custom_agent_eval/eval.sh
```

`AGENT` accepts a built-in name, an entry-point name, or a `pkg.module:object` path — hiBench passes
it through `-p agent=` unchanged, and `hiagent serve` resolves it the same way `hiagent run` does.
To fan a suite across GPUs, use `examples/benchmark/launch.py` instead.

hiBench owns the episode loop, seeds, budget and scoring; hiAgent only drives the agent. The score
is hiBench's referee verdict; the agent's self-report is recorded alongside but does not count.

## Training

Not here. Training is orchestrated by hiTrain; the recipe will live in `examples/distill_decider/`
when hiTrain has code.
