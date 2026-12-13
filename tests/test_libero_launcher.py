"""The ``examples/benchmark/launch.py`` parallel-eval launcher, offline.

Fast unit tests cover the pure orchestration helpers. One end-to-end test really spawns two worker
subprocesses on hiBench's dependency-free ``reach`` benchmark with the built-in ``idle`` policy and
merges their summaries -- the whole enumerate -> slice -> spawn -> merge chain, with no GPU, no
simulator, and no model. ``echo`` cannot drive a worker (it needs a Python callable the CLI cannot
carry), so ``idle`` stands in; the hiagent+echo path itself is covered in-process by test_bench.py.

Needs the ``hiagent[bench]`` extra (hibench + hirobot). Skipped if they are not installed.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

pytest.importorskip("hibench")
pytest.importorskip("hirobot")

_LAUNCH = pathlib.Path(__file__).resolve().parent.parent / "examples" / "benchmark" / "launch.py"
_spec = importlib.util.spec_from_file_location("libero_launch", _LAUNCH)
assert _spec is not None and _spec.loader is not None
launch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch)


# --- pure helpers -----------------------------------------------------------------------------

def test_parse_gpus():
    assert launch.parse_gpus("none") is None
    assert launch.parse_gpus("NONE") is None
    assert launch.parse_gpus("0,1,3") == [0, 1, 3]
    assert launch.parse_gpus("2") == [2]


def test_slice_tasks_round_robin():
    assert launch.slice_tasks([0, 1, 2, 3, 4], 2) == [[0, 2, 4], [1, 3]]


def test_slice_tasks_drops_empty_when_fewer_tasks_than_workers():
    assert launch.slice_tasks([0, 1], 4) == [[0], [1]]


def test_slice_tasks_covers_every_id_once():
    ids = list(range(13))
    recombined = sorted(i for s in launch.slice_tasks(ids, 4) for i in s)
    assert recombined == ids


def test_format_task_spec_round_trips_through_parse():
    ids = [0, 2, 4, 7]
    assert launch.parse_task_ids(launch.format_task_spec(ids)) == ids


def test_parse_task_ids_ranges():
    assert launch.parse_task_ids("0,3,5-9") == [0, 3, 5, 6, 7, 8, 9]
    assert launch.parse_task_ids("") is None


def test_worker_env_binds_card():
    assert launch.worker_env(2)["CUDA_VISIBLE_DEVICES"] == "2"


def test_worker_env_none_leaves_card_unset(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    assert "CUDA_VISIBLE_DEVICES" not in launch.worker_env(None)


def _cmd(task_spec: str) -> list[str]:
    return launch.build_worker_command(
        benchmark="libero", policy="hiagent", agent="rpent", backend="claude",
        options={"suite": "libero_goal"}, trials=5, max_steps=None, task_spec=task_spec,
        out_path="/tmp/w.json", episodes_path="/tmp/w.jsonl",
        continue_on_error=False, resume=False)


def test_build_worker_command_differs_only_in_tasks():
    """The spec-equality guarantee merge depends on: two slices give identical argv but --tasks."""
    a, b = _cmd("0,2,4"), _cmd("1,3")
    ia, ib = a.index("--tasks"), b.index("--tasks")
    assert a[ia + 1] == "0,2,4" and b[ib + 1] == "1,3"
    assert a[:ia] + a[ia + 2:] == b[:ib] + b[ib + 2:]


def test_build_worker_command_carries_policy_options_and_flags():
    cmd = launch.build_worker_command(
        benchmark="libero", policy="hiagent", agent="openeta", backend="claude",
        options={}, trials=3, max_steps=200, task_spec="0-1",
        out_path="/tmp/w0.json", episodes_path="/tmp/w0.jsonl",
        continue_on_error=True, resume=True)
    assert "-p" in cmd and "agent=openeta" in cmd and "backend=claude" in cmd
    assert cmd[cmd.index("--trials") + 1] == "3"
    assert cmd[cmd.index("--max-steps") + 1] == "200"
    assert "--continue-on-error" in cmd and "--resume" in cmd


def test_build_worker_command_idle_drops_agent_backend():
    cmd = launch.build_worker_command(
        benchmark="reach", policy="idle", agent="rpent", backend="claude",
        options={}, trials=1, max_steps=None, task_spec="0",
        out_path="/tmp/w0.json", episodes_path="/tmp/w0.jsonl",
        continue_on_error=False, resume=False)
    assert "-p" not in cmd
    assert not any(a.startswith(("agent=", "backend=")) for a in cmd)


# --- main() failure handling (subprocess stubbed) ---------------------------------------------

def test_main_aborts_without_merge_when_a_worker_fails(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(launch, "run_workers", lambda cmds, envs, logs: [0, 1])
    merged = []
    monkeypatch.setattr(launch, "merge_results",
                        lambda *a, **k: merged.append(a) or 0)
    code = launch.main(
        ["reach", "--policy", "idle", "--gpus", "none", "--workers", "2",
         "--out-dir", str(tmp_path)])
    assert code == 1
    assert merged == []  # merge never attempted
    assert "exited 1" in capsys.readouterr().err


def test_main_merge_partial_pools_survivors(monkeypatch, tmp_path):
    monkeypatch.setattr(launch, "run_workers", lambda cmds, envs, logs: [0, 1])
    (tmp_path / "w0.json").write_text("{}")  # survivor summary present
    captured = {}
    monkeypatch.setattr(launch, "merge_results",
                        lambda paths, wall, out: captured.update(paths=paths, out=out) or 0)
    code = launch.main(
        ["reach", "--policy", "idle", "--gpus", "none", "--workers", "2",
         "--merge-partial", "--out-dir", str(tmp_path)])
    assert code == 0
    assert captured["paths"] == [str(tmp_path / "w0.json")]


def test_main_rejects_workers_with_gpu_list(tmp_path):
    code = launch.main(
        ["reach", "--policy", "idle", "--gpus", "0,1", "--workers", "2",
         "--out-dir", str(tmp_path)])
    assert code == 2


# --- real-subprocess end to end ---------------------------------------------------------------

def test_e2e_reach_idle_two_workers_merges(tmp_path):
    """Really spawn 2 workers on reach+idle and merge: enumerate -> slice -> spawn -> merge."""
    code = launch.main(
        ["reach", "--policy", "idle", "--gpus", "none", "--workers", "2",
         "--trials", "1", "--out-dir", str(tmp_path)])
    assert code == 0, (tmp_path / "w0.log").read_text() if (tmp_path / "w0.log").exists() else code

    summary_path = tmp_path / "summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text())
    assert summary["benchmark"] == "reach"

    # Every reach task scored exactly once across the two workers, no (task_id, trial) overlap.
    episodes = summary["per_episode"]
    keys = [(e["task_id"], e["trial"]) for e in episodes]
    assert len(keys) == len(set(keys))
    assert {e["task_id"] for e in episodes} == {0, 1, 2}

    # Both workers wrote their own summary + resume log.
    for i in range(2):
        assert (tmp_path / f"w{i}.json").exists()
        assert (tmp_path / f"w{i}.episodes.jsonl").exists()
