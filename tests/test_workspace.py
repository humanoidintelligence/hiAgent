"""Tests for the workspace directory convention (harness-core section 2.4)."""
from __future__ import annotations

from hiagent.workspace import Workspace


def test_layout_created(tmp_path):
    ws = Workspace.create(tmp_path / "ws", task="do the thing", agents="agent notes")
    assert ws.skills_dir.is_dir()
    assert ws.memory_dir.is_dir()
    assert (ws.root / "runs").is_dir()
    assert ws.read_task() == "do the thing"
    assert ws.read_agents() == "agent notes"


def test_runs_are_isolated_and_listed(tmp_path):
    ws = Workspace.create(tmp_path / "ws")
    ws.run_dir("ep1")
    ws.write_result("ep2", {"stop_reason": "finished"})
    assert ws.list_runs() == ["ep1", "ep2"]
    assert (ws.run_dir("ep2") / "result.json").is_file()


def test_invalid_episode_id_rejected(tmp_path):
    import pytest

    ws = Workspace.create(tmp_path / "ws")
    for bad in ("../escape", "a/b", "", "."):
        with pytest.raises(ValueError):
            ws.run_dir(bad)


def test_skills_and_memory_persist_across_runs(tmp_path):
    root = tmp_path / "campaign"
    first = Workspace.create(root)
    (first.skills_dir / "grasp.py").write_text("# learned skill", encoding="utf-8")
    (first.memory_dir / "facts.md").write_text("the mug is heavy", encoding="utf-8")
    assert first.has_campaign_state()

    # A later run opens the same directory and sees the campaign state.
    second = Workspace.create(root)
    assert (second.skills_dir / "grasp.py").read_text(encoding="utf-8") == "# learned skill"
    assert second.has_campaign_state()


def test_temporary_cleans_up():
    with Workspace.temporary(task="t") as ws:
        root = ws.root
        assert root.is_dir()
    assert not root.is_dir()
