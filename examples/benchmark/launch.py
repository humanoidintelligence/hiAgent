"""Parallel eval launcher: shard a hiBench benchmark's tasks across worker processes.

starVLA-style orchestration, but built on hiBench's own out-of-process primitives rather than
reimplementing them. ``run_benchmark`` is serial by design (its sim's GL context binds to the
thread that creates it, so in-process threading is unsafe), so parallelism is one worker process
per task slice. hiBench already ships every piece a worker needs: ``hibench run <bench> --tasks
<slice> --out wN.json`` writes a per-worker summary (plus a ``wN.episodes.jsonl`` resume log), and
``hibench merge w0.json w1.json ...`` pools them into one scored ``SuiteResult``. This launcher only
enumerates the tasks, round-robins them into slices, spawns one GPU-pinned ``hibench run`` per
slice, waits, and shells ``hibench merge`` over the summaries. It changes nothing in hiBench.

Every worker command is built from one shared set of options and differs only in ``--tasks``, so the
per-worker ``meta["spec"]`` is identical by construction -- ``SuiteResult.merge`` rejects parts whose
specs differ, so this is a hard requirement, not a nicety.

Offline (no GPU, no simulator): ``--gpus none`` binds no card and uses ``--workers`` for the slice
count. The built-in ``reach`` benchmark with ``--policy idle`` exercises the whole chain this way.
On a GPU box ``--gpus 0,1,2,3`` runs one worker per card (``CUDA_VISIBLE_DEVICES`` per process).

    python examples/benchmark/launch.py reach --policy idle --gpus none --workers 2 --out-dir /tmp/reach_eval
    python examples/benchmark/launch.py libero -a rpent --backend claude --gpus 0,1,2,3 --trials 5 --out-dir runs/libero

The default ``--policy`` is the hiBench glue by file path (``examples/benchmark/hibench_policy.py:HiAgentPolicy``),
since hiAgent no longer registers a ``hibench.policies`` entry point. Pass ``--policy idle`` for the
dependency-free offline chain, or any other ``path:Class`` / ``module:Class`` hiBench accepts.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

#: The hiBench glue, by path from this launcher (its own directory, examples/benchmark/). hiAgent
#: dropped its ``hibench.policies`` entry point, so the registered name ``hiagent`` no longer loads;
#: hiBench's ``--policy path:Class`` loads the glue directly.
_GLUE = Path(__file__).resolve().parent / "hibench_policy.py"
DEFAULT_POLICY = f"{_GLUE}:HiAgentPolicy"


def parse_gpus(spec: str) -> list[int] | None:
    """``"0,1,3"`` -> ``[0, 1, 3]``; ``"none"`` -> ``None`` (bind no card)."""
    spec = spec.strip()
    if spec.lower() == "none":
        return None
    return [int(part) for part in spec.split(",") if part.strip() != ""]


def parse_task_ids(spec: str) -> list[int] | None:
    """``"0,3,5-9"`` -> ``[0, 3, 5, 6, 7, 8, 9]``; empty means all tasks (``None``).

    Mirrors ``hibench.runner.parse_task_ids`` so a ``--tasks`` subset is read the same way the
    workers will read the slices this launcher hands them back.
    """
    spec = spec.strip()
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        lo, _, hi = part.strip().partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def enumerate_task_ids(benchmark: str, options: dict) -> list[int]:
    """Every task id in ``benchmark``, via hiBench's Python API (no sim started).

    ``hibench`` is imported here, not at module load, so importing this launcher (e.g. in tests)
    needs neither hibench nor its benchmark extras.
    """
    from hibench.registry import make_benchmark

    return [task.task_id for task in make_benchmark(benchmark, **options).tasks()]


def slice_tasks(task_ids: list[int], n: int) -> list[list[int]]:
    """Round-robin ``task_ids`` into ``n`` slices, dropping any empty one.

    ``task_ids[i::n]`` spreads neighbouring ids across workers; empty slices are dropped so fewer
    tasks than workers simply spawns fewer workers (the surplus cards go unused).
    """
    slices = [task_ids[i::n] for i in range(n)]
    return [s for s in slices if s]


def format_task_spec(ids: list[int]) -> str:
    """``[0, 2, 4]`` -> ``"0,2,4"``; round-trips through :func:`parse_task_ids`."""
    return ",".join(str(i) for i in ids)


def build_worker_command(
    *,
    benchmark: str,
    policy: str,
    agent: str,
    backend: str,
    options: dict,
    trials: int | None,
    max_steps: int | None,
    task_spec: str,
    out_path: str,
    episodes_path: str,
    continue_on_error: bool,
    resume: bool,
) -> list[str]:
    """One worker's ``python -m hibench.cli run ...`` argv.

    Invoked as a module so no console script needs to be on ``PATH``. Identical for every worker
    except ``--tasks``, which is what keeps the merge specs equal. For the ``idle`` policy the
    ``agent``/``backend`` policy options are dropped (it takes neither).
    """
    cmd = [sys.executable, "-m", "hibench.cli", "run", benchmark, "--policy", policy]
    if policy != "idle":
        cmd += ["-p", f"agent={agent}", "-p", f"backend={backend}"]
    for key, value in options.items():
        cmd += ["-o", f"{key}={json.dumps(value)}"]
    cmd += ["--tasks", task_spec]
    if trials is not None:
        cmd += ["--trials", str(trials)]
    if max_steps is not None:
        cmd += ["--max-steps", str(max_steps)]
    cmd += ["--out", out_path, "--episodes", episodes_path]
    if continue_on_error:
        cmd.append("--continue-on-error")
    if resume:
        cmd.append("--resume")
    return cmd


def worker_env(gpu: int | None) -> dict[str, str]:
    """A copy of the environment with ``CUDA_VISIBLE_DEVICES`` set to ``gpu`` (unset if ``None``)."""
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    else:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


def run_workers(
    commands: list[list[str]], envs: list[dict[str, str]], log_paths: list[str]
) -> list[int]:
    """Spawn every worker, then wait for all (starVLA's ``&`` ... ``wait``).

    Each worker's stdout and stderr go to its ``wN.log``. Returns the exit codes in worker order.
    """
    with contextlib.ExitStack() as stack:
        procs = []
        for cmd, env, log_path in zip(commands, envs, log_paths):
            log = stack.enter_context(open(log_path, "w"))
            procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
        return [p.wait() for p in procs]


def merge_results(out_paths: list[str], wall_s: float, summary_path: str) -> int:
    """Shell ``hibench merge`` over the worker summaries into ``summary_path``.

    Shelling the CLI (rather than importing ``SuiteResult.merge``) reuses its spec-diff error
    message, per-task summary print, and ``episodes_per_hour`` bookkeeping with no duplication.
    """
    cmd = [sys.executable, "-m", "hibench.cli", "merge", *out_paths,
           "--wall-s", str(wall_s), "--out", summary_path]
    return subprocess.call(cmd)


def _parse_options(pairs: list[str]) -> dict:
    """``["k=1", "s=hi"]`` -> ``{"k": 1, "s": "hi"}``; values parsed as JSON when possible.

    Matches hiBench's ``-o`` parsing so the options enumerated here construct the same benchmark the
    workers will.
    """
    out: dict = {}
    for pair in pairs:
        key, _, raw = pair.partition("=")
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            out[key] = raw
    return out


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="launch.py", description="Shard a hiBench benchmark across worker processes.")
    p.add_argument("benchmark", nargs="?", default="libero", help="hiBench benchmark name")
    p.add_argument("-a", "--agent", default="rpent", help="hiAgent agent (passed as -p agent=)")
    p.add_argument("--backend", default="claude", help="model backend (passed as -p backend=)")
    p.add_argument("--policy", default=DEFAULT_POLICY,
                   help="hibench policy path:Class or module:Class (default: the glue; use 'idle' offline)")
    p.add_argument("--gpus", required=True,
                   help="'0,1,2,3' (one worker per card) or 'none' (no card; use --workers)")
    p.add_argument("--workers", type=int, default=None,
                   help="slice count when --gpus none; ignored (and rejected) with a GPU list")
    p.add_argument("--trials", type=int, default=None, help="episodes per task (identical per worker)")
    p.add_argument("--max-steps", type=int, default=None, help="step budget (identical per worker)")
    p.add_argument("--tasks", default="", help="task subset, e.g. 0-9 (default: all)")
    p.add_argument("-o", "--option", action="append", default=[], metavar="KEY=VALUE",
                   help="benchmark option (repeatable), identical for every worker")
    p.add_argument("--out-dir", required=True, help="holds wN.json, wN.episodes.jsonl, wN.log, summary.json")
    p.add_argument("--continue-on-error", action="store_true", help="forwarded to each worker")
    p.add_argument("--resume", action="store_true", help="forwarded to each worker")
    p.add_argument("--merge-partial", action="store_true",
                   help="merge the summaries that exist even if a worker failed (debugging)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    gpus = parse_gpus(args.gpus)

    if gpus is not None:
        if args.workers is not None:
            print("error: --workers is ambiguous with an explicit --gpus list; drop one",
                  file=sys.stderr)
            return 2
        n_workers = len(gpus)
    else:
        n_workers = args.workers or 1

    options = _parse_options(args.option)
    subset = parse_task_ids(args.tasks)
    task_ids = subset if subset is not None else enumerate_task_ids(args.benchmark, options)
    if not task_ids:
        print(f"error: benchmark {args.benchmark!r} has no tasks to run", file=sys.stderr)
        return 2

    slices = slice_tasks(task_ids, n_workers)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    commands, envs, logs, out_paths = [], [], [], []
    for i, task_slice in enumerate(slices):
        out_path = str(out_dir / f"w{i}.json")
        episodes_path = str(out_dir / f"w{i}.episodes.jsonl")
        commands.append(build_worker_command(
            benchmark=args.benchmark, policy=args.policy, agent=args.agent, backend=args.backend,
            options=options, trials=args.trials, max_steps=args.max_steps,
            task_spec=format_task_spec(task_slice), out_path=out_path, episodes_path=episodes_path,
            continue_on_error=args.continue_on_error, resume=args.resume))
        envs.append(worker_env(gpus[i] if gpus is not None else None))
        logs.append(str(out_dir / f"w{i}.log"))
        out_paths.append(out_path)

    print(f"{args.benchmark}: {len(task_ids)} tasks over {len(slices)} worker(s) -> {out_dir}")
    start = time.monotonic()
    codes = run_workers(commands, envs, logs)
    wall_s = time.monotonic() - start

    failed = [i for i, code in enumerate(codes) if code != 0]
    if failed:
        for i in failed:
            print(f"error: worker {i} exited {codes[i]}; see {logs[i]}", file=sys.stderr)
        if not args.merge_partial:
            print("not merging (use --merge-partial to pool the survivors)", file=sys.stderr)
            return 1

    present = [p for p in out_paths if Path(p).exists()]
    if not present:
        print("error: no worker summary was written; nothing to merge", file=sys.stderr)
        return 1
    summary_path = str(out_dir / "summary.json")
    return merge_results(present, wall_s, summary_path)


if __name__ == "__main__":
    raise SystemExit(main())
