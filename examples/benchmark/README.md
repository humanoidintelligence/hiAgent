# examples/benchmark/ — hiBench glue and LIBERO eval

Files that wire hiAgent to the hi-series tools (hiBench, and later hiTrain), kept **out** of the
`hiagent` package so the core imports none of them. hiBench loads the glue by file path; nothing
here is imported by `src/hiagent`. The dependency runs one way: the other examples (e.g.
`examples/custom_agent_eval/`) build on this directory, which builds on the core.

Contents:

- `hibench_policy.py` — the hiBench policy glue (shared by every script here).
- `hibench_libero.sh` — single-process LIBERO eval (one serve, no sharding).
- `launch.py` — parallel eval launcher (fan a suite across GPU-bound workers, then `hibench merge`).

## Naming convention

Prefix each file by the tool it wires, so one directory holds several integrations:

- `hibench_policy.py` — the hiBench policy glue. `class HiAgentPolicy(Policy)` with an explicit
  `name = "hiagent"`. hiBench loads it with `--policy <path>/hibench_policy.py:HiAgentPolicy`
  (by file path, under a random module name), so the class sets `name` itself rather than deriving
  it from `__name__`. Self-contained: it imports only the hiAgent core package, `hibench` and
  `hirobot[mcp]`, never a sibling here (this directory is not on `sys.path`).
- `hibench_<suite>.sh` — one script per suite, e.g. `hibench_libero.sh`: start `hiagent serve`,
  then `hibench run`. Identity (`-p agent=`, `-p backend=`) is fixed in the script; suite, ports,
  paths and credentials come from the environment.
- `hitrain_*.py` — future, same idea.

**Never name a file `hibench.py`** (or `hivla.py`, …): when this directory is on `sys.path`, a module
with a tool's name shadows that tool's package.

## Why glue lives here, not in `src/`

The core package has no hibench dependency: `import hiagent` must not pull `hibench`
(`tests/test_core_no_hibench.py` guards this), and `pyproject.toml` has no `hibench.policies` entry
point. So the policy that scores a run through hiBench is a script here, loaded by path, reusing the
hibench-free core (`hiagent.bench.run_on_robot`, `hiagent serve`).

## Install (the bench environment)

One LIBERO suite per environment, per the task doc:

```
pip install -e ".[bench]"          # in the hiagent conda env (hirobot[mcp], not on PyPI; see its docs — no hibench)
pip install "hibench[libero]"      # hibench itself, plus the LIBERO suite (not on PyPI; see its docs)
export MUJOCO_GL=egl               # or osmesa
export LIBERO_CONFIG_PATH=/path/to/libero/config
export ANTHROPIC_API_KEY=...       # for the claude backend
```

hiAgent's core no longer depends on hibench, so `[bench]` installs only `hirobot[mcp]`; `hibench`
comes from the line above. Both scripts default `--policy` to the glue by path
(`hibench_policy.py:HiAgentPolicy`), since hiAgent registers no policy entry point.

## Single process — `hibench_libero.sh`

One serve, one suite, no sharding or merge. Start `hiagent serve` (the agent runs in the hiAgent
environment), then `hibench run` scores one LIBERO suite against it over the remote policy/env split.
Identity (`-p agent=`, `-p backend=`) is fixed in the script; suite, task subset, ports and
credentials come from the environment.

```
TASKS=0 TRIALS=1 OUT_DIR=runs/smoke ./examples/benchmark/hibench_libero.sh
AGENT=rpent BACKEND=claude SUITE=libero_spatial ./examples/benchmark/hibench_libero.sh
```

Or the hibench CLI directly:

```
hibench run libero \
    --policy "$PWD/examples/benchmark/hibench_policy.py:HiAgentPolicy" \
    -p agent=rpent -p backend=claude -p endpoint=http://127.0.0.1:8021
```

## Parallel across GPUs — `launch.py`

Split a hiBench benchmark's tasks across GPU-bound worker processes, each a `hibench run`
subprocess, then `hibench merge` their summaries into one scored result. It changes nothing in
hiBench: `run_benchmark` is serial by design (the sim's GL context binds to its creating thread, so
in-process threading is unsafe), and hiBench already ships the sharding, per-worker summary,
resume log, and merge. This launcher is only the orchestration layer on top.

Every worker command is built from one shared set of options and differs only in `--tasks`, so the
per-worker run spec is identical and `hibench merge` accepts the parts. There is deliberately no way
to vary `-p`/`-o`/`--trials`/`--max-steps` per worker.

### Offline smoke (any machine, no GPU, no simulator)

```
python examples/benchmark/launch.py reach --policy idle --gpus none --workers 2 --out-dir /tmp/reach_eval
```

`reach` is hiBench's dependency-free toy benchmark and `idle` its built-in no-op policy, so this
runs the whole chain — enumerate tasks, round-robin into 2 slices, spawn 2 `hibench run`
subprocesses, `hibench merge` — without a card or a model. Read the overall success rate from
`/tmp/reach_eval/summary.json`.

### Real LIBERO on a GPU box

Run one worker per card:

```
python examples/benchmark/launch.py libero -a rpent --backend claude \
    --gpus 0,1,2,3 --trials 5 --out-dir runs/libero_rpent
```

`--out-dir` collects, per worker `N`: `wN.json` (summary), `wN.episodes.jsonl` (per-episode resume
log), `wN.log` (that worker's stdout/stderr). The merged overall success rate is in
`runs/libero_rpent/summary.json`.

### Small-sample alignment

Reproduce a reference number on a subset before a full sweep:

```
python examples/benchmark/launch.py libero -a rpent --gpus 0,1,2,3 --tasks 0-3 --trials 1 --out-dir runs/smoke
```

The run spec (and therefore merge compatibility) is identical no matter how the tasks are sliced, so
a subset run and a full run differ only in which tasks were scored.

### Resume

Rerun the exact same command with `--resume`. Each worker continues its own `wN.episodes.jsonl`,
skipping episodes already recorded. Changing `--trials` or an option between runs will raise a spec
mismatch in the worker — the correct, loud behavior.

### Options

| flag | default | meaning |
|---|---|---|
| `benchmark` (positional) | `libero` | hiBench benchmark name |
| `-a, --agent` | `rpent` | hiAgent agent, passed as `-p agent=` |
| `--backend` | `claude` | model backend, passed as `-p backend=` |
| `--policy` | glue by path (`hibench_policy.py:HiAgentPolicy`) | hibench policy; use `idle` for offline runs, or another `path:Class` to override |
| `--gpus` | required | `0,1,2,3` (one worker per card) or `none` (no card; use `--workers`) |
| `--workers` | `len(gpus)` | slice count when `--gpus none`; rejected with a GPU list |
| `--trials` | protocol | episodes per task, identical for every worker |
| `--max-steps` | per-task | step budget, identical for every worker |
| `--tasks` | all | task subset, e.g. `0-9` |
| `-o, --option` | — | benchmark option (repeatable), identical for every worker |
| `--out-dir` | required | holds `wN.json`, `wN.episodes.jsonl`, `wN.log`, `summary.json` |
| `--continue-on-error` | off | forwarded to each worker |
| `--resume` | off | forwarded to each worker |
| `--merge-partial` | off | merge the summaries that exist even if a worker crashed (debugging) |

### Troubleshooting

- **merge reports a spec diff**: some worker got a different `-p`/`-o`/`--trials`/`--max-steps`.
  Workers must share everything but `--tasks`.
- **a `wN.json` is missing**: that worker crashed before writing its summary; read its `wN.log`.
  By default the launcher aborts without merging when any worker exits nonzero.
- **fewer tasks than GPUs**: empty slices are dropped, so only as many workers as tasks are
  spawned and the surplus cards stay idle. This is not an error.

The bench environment needs `hibench` and `hirobot[mcp]`; model credentials come from the
environment (`ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN` for `claude`, the agent's `api_key_env`
for `api`).
