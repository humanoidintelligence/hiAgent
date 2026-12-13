"""The Codex backend against a fake app-server: handshake, dynamic tools, recovery, cleanup."""
from __future__ import annotations

import json
import os
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

from hiagent.backends.model.base import Image, Text, ToolDef
from hiagent.backends.model.codex import CodexBackend, child_environment, is_network, launch_command
from hiagent.types import AgentError

FAKE = Path(__file__).with_name("fake_codex.py")
TOOLS = [ToolDef("robot_act", "act", {"type": "object"}), ToolDef("detect", "d", {})]

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    exe = tmp_path / "codex"
    exe.write_text(f"#!/bin/sh\nexec {sys.executable} {FAKE} \"$@\"\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    log, argv = tmp_path / "log.jsonl", tmp_path / "argv.json"
    # child_environment passes only an allowlist; the fake reads its settings from files.
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")

    def make(script, **config):
        env_file = tmp_path / "env.sh"
        env_file.write_text("")
        exe.write_text("#!/bin/sh\n"
                       f"export FAKE_CODEX_SCRIPT='{script}' FAKE_CODEX_LOG='{log}' "
                       f"FAKE_CODEX_ARGV='{argv}'\n"
                       f"exec {sys.executable} {FAKE} \"$@\"\n")
        backend = CodexBackend({"overload_backoff_s": 0, "network_backoff_s": 0, **config})
        return backend

    def messages():
        return [json.loads(line) for line in log.read_text().splitlines()]

    make.messages = messages
    make.argv = lambda: json.loads(argv.read_text())
    return make


def test_handshake_dynamic_tools_and_tool_round_trip(fake):
    session = fake("call:detect,call:robot_act").open("dev instructions", TOOLS)
    turn = session.begin([Text("packet"), Image(b"\x89PNG", "image/png")])
    assert turn.kind == "tool_call" and turn.name == "detect" and turn.call_id == "c1"
    assert turn.usage.input_tokens == 100 and turn.usage.cache_read_input_tokens == 50
    turn = session.answer("c1", [Text("2 boxes"), Image(b"img")], is_error=False)
    assert turn.name == "robot_act" and turn.usage.input_tokens == 100
    session.close()
    sent = fake.messages()
    start = next(m for m in sent if m.get("method") == "thread/start")["params"]
    assert start["developerInstructions"] == "dev instructions"
    assert [t["name"] for t in start["dynamicTools"]] == ["robot_act", "detect"]
    assert start["approvalPolicy"] == "never" and start["ephemeral"] is True
    first = next(m for m in sent if m.get("method") == "turn/start")["params"]["input"]
    assert first[0] == {"type": "text", "text": "packet"}
    assert first[1]["url"].startswith("data:image/png;base64,")
    reply = next(m for m in sent if "result" in m)
    assert reply["result"]["success"] is True
    assert reply["result"]["contentItems"][0] == {"type": "inputText", "text": "2 boxes"}
    argv = fake.argv()
    assert argv[:3] == ["app-server", "--stdio", "--strict-config"]
    assert "web_search=\"disabled\"" in argv and "mcp_servers={}" in argv
    assert "features.shell_tool=false" in argv


def test_ended_turn_then_nudge(fake):
    session = fake("end,call:robot_act").open("s", TOOLS)
    turn = session.begin([Text("p")])
    assert turn.kind == "ended" and turn.text == "thinking aloud"
    assert session.nudge([Text("again")]).kind == "tool_call"
    session.close()


def test_overload_is_retried_in_a_new_turn(fake):
    session = fake("overload,call:robot_act").open("s", TOOLS)
    assert session.begin([Text("p")]).name == "robot_act"
    assert sum(m.get("method") == "turn/start" for m in fake.messages()) == 2
    session.close()


def test_approval_request_fails(fake):
    session = fake("approval").open("s", TOOLS)
    with pytest.raises(AgentError) as info:
        session.begin([Text("p")])
    assert info.value.code == "unexpected_request"
    session.close()


def test_timeout_and_close_reap_the_child(fake):
    session = fake("hang", timeout_s=0.5).open("s", TOOLS)
    with pytest.raises(AgentError) as info:
        session.begin([Text("p")])
    assert info.value.code == "action_wait_timeout"
    proc = session.server.proc
    session.close()
    assert proc.poll() is not None


def test_close_from_another_thread_cancels(fake):
    session = fake("hang").open("s", TOOLS)
    timer = threading.Timer(0.5, session.close)
    timer.start()
    started = time.monotonic()
    with pytest.raises(AgentError) as info:
        session.begin([Text("p")])
    elapsed = time.monotonic() - started
    timer.join(10)
    assert info.value.code in ("cancelled", "app_server_exited"), info.value.code
    assert elapsed < 5
    # close may land before, during or after the child starts; once it returns no child is left.
    assert session.server is None or session.server.proc.poll() is not None, info.value.code


def test_close_before_begin_starts_no_child(fake):
    session = fake("call:robot_act").open("s", TOOLS)
    session.close()
    with pytest.raises(AgentError) as info:
        session.begin([Text("p")])
    assert info.value.code == "cancelled" and session.server is None


def test_helpers(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    assert "OPENAI_API_KEY" not in child_environment()
    argv = launch_command("codex", tmp_path, "gpt-6-astra", "openai", "high")
    assert 'model="gpt-6-astra"' in argv
    assert is_network({"codexErrorInfo": {"responseStreamDisconnected": {}}})
    assert not is_network({"codexErrorInfo": {"httpConnectionFailed": {"httpStatusCode": 401}}})
    assert not is_network({"message": "quota exceeded, network error"})


def test_preflight_without_codex(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    assert "not on PATH" in CodexBackend({}).preflight()[0]
