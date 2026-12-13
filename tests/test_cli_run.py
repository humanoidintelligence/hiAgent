"""``hiagent run``: run one task to the end, offline (echo) or over MCP.

The offline path uses no model and no robot: the ``echo`` backend finishes at once, so the test
exercises the real registry/build/loop and asserts the printed/JSON result. The MCP path is covered
by stubbing ``drive_agent_over_mcp`` (no network), asserting the task/config reach it and that a
connection failure becomes a clean exit-2 message rather than a traceback.
"""
from __future__ import annotations

import json
import sys
import textwrap

from hiagent.cli import main
from hiagent.run import RunResult
from hiagent.types import Usage


def test_offline_echo_run(capsys):
    rc = main(["run", "--agent", "tool_calls", "--task", "pick up the cube", "--backend", "echo"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "stop_reason: finished" in out
    assert "answer:" in out


def test_offline_json(capsys):
    rc = main(["run", "--agent", "tool_calls", "--task", "hi", "--backend", "echo", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["stop_reason"] == "finished"
    assert "answer" in payload and "usage" in payload and "steps" in payload
    assert payload["config_hash"]  # a non-empty fingerprint
    assert payload["run_spec"]["config_hash"] == payload["config_hash"]
    assert payload["run_spec"]["agent"] == "tool_calls"


def test_offline_cell_agent(capsys):
    # code_writes is a bridge agent (tools_via="bridge"); it must also run offline.
    rc = main(["run", "--agent", "code_writes", "--task", "move", "--backend", "echo"])
    assert rc == 0
    assert "finished" in capsys.readouterr().out


def test_unknown_agent_exit_2(capsys):
    rc = main(["run", "--agent", "no_such_agent", "--task", "hi", "--backend", "echo"])
    assert rc == 2
    assert "unknown agent" in capsys.readouterr().err


def test_path_agent(tmp_path, capsys):
    mod = tmp_path / "cli_user_agent.py"
    mod.write_text(textwrap.dedent("""
        from hiagent.agents import AgentSpec
        def _b(backend, prompt=None, config=None, tools=(), agent_id="cliuser"):
            from hiagent.agents.tool_calls import build
            return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id)
        SPEC = AgentSpec(name="cliuser", build=_b, backends=("echo",), description="x", wired=True)
    """))
    sys.path.insert(0, str(tmp_path))
    try:
        rc = main(["run", "--agent", "cli_user_agent:SPEC", "--task", "hello", "--backend", "echo"])
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("cli_user_agent", None)
    assert rc == 0
    assert "finished" in capsys.readouterr().out


def test_mcp_path_passes_args(monkeypatch, capsys):
    seen = {}

    def fake_drive(mcp_url, instruction, *, config, limits=None, handle=None):
        seen["url"] = mcp_url
        seen["instruction"] = instruction
        seen["config"] = dict(config)
        return RunResult(answer="done", stop_reason="finished", usage=Usage(requests=2),
                         latency_s=0.1, steps=2)

    monkeypatch.setattr("hiagent.serve.drive_agent_over_mcp", fake_drive)
    rc = main(["run", "--agent", "tool_calls", "--task", "grab", "--backend", "claude",
               "--mcp", "http://127.0.0.1:9/mcp"])
    assert rc == 0
    assert seen["url"] == "http://127.0.0.1:9/mcp"
    assert seen["instruction"] == "grab"
    assert seen["config"]["agent"] == "tool_calls" and seen["config"]["backend"] == "claude"


def test_mcp_unreachable_is_clean(monkeypatch, capsys):
    def boom(*a, **k):
        raise ConnectionError("refused")

    monkeypatch.setattr("hiagent.serve.drive_agent_over_mcp", boom)
    rc = main(["run", "--agent", "tool_calls", "--task", "x", "--backend", "claude",
               "--mcp", "http://127.0.0.1:9/mcp"])
    assert rc == 2
    assert "could not reach MCP server" in capsys.readouterr().err


def test_limits_passed(monkeypatch):
    captured = {}

    def fake_run(task, *, agent, backend, tools=(), workspace=None, limits=None, handle=None):
        captured["max"] = limits.max_policy_calls
        captured["wall"] = limits.wall_clock_s
        return RunResult(answer="", stop_reason="finished", usage=Usage(), latency_s=0.0)

    monkeypatch.setattr("hiagent.run.run", fake_run)
    rc = main(["run", "--agent", "tool_calls", "--task", "x", "--backend", "echo",
               "--max-calls", "3", "--wall-clock-s", "5"])
    assert rc == 0
    assert captured["max"] == 3 and captured["wall"] == 5.0
