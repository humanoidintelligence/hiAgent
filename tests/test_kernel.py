"""The tier-B cell kernel: a confined worker subprocess running Python cells that call ``robot``.

These start a real worker subprocess (no model, MCP or robot — the dispatch callback is a Python
function playing the bridge) and check cell execution, persistent namespace, call forwarding,
error handling, the workspace file guard, the import allowlist, and honest sandbox self-reporting.
The sandbox layers degrade on a kernel without Landlock/seccomp; the tests assert the *note* is
truthful rather than assuming confinement held.
"""
from __future__ import annotations

import pytest

from hiagent.sandbox.host import CallFailed, Kernel, Stop


def _echo_dispatch(log):
    def dispatch(name, args, kwargs):
        log.append((name, args, kwargs))
        if name == "fail":
            raise CallFailed("ValueError", "bad arg")
        if name == "stop":
            raise Stop("episode over")
        return {"name": name, "args": list(args), "kwargs": dict(kwargs)}

    return dispatch


@pytest.fixture
def kernel(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    log: list = []
    k = Kernel(ws, _echo_dispatch(log), cpu_s=20.0, idle_s=20.0, total_s=60.0)
    k.log_calls = log
    try:
        yield k
    finally:
        k.close()


def test_cell_runs_and_captures_output(kernel):
    result = kernel.run("print('hello'); 2 + 3")
    assert result.error is None
    assert "hello" in result.output
    assert "5" in result.output  # the trailing expression is echoed


def test_namespace_persists_between_cells(kernel):
    assert kernel.run("x = 41").error is None
    result = kernel.run("print(x + 1)")
    assert result.error is None
    assert "42" in result.output


def test_robot_calls_are_forwarded_to_dispatch(kernel):
    result = kernel.run("r = robot.detect('cup', conf=0.5); print(r['name'], r['args'], r['kwargs'])")
    assert result.error is None
    assert "detect ['cup'] {'conf': 0.5}" in result.output
    assert kernel.log_calls == [("detect", ("cup",), {"conf": 0.5})]


def test_call_failure_surfaces_in_cell_as_exception(kernel):
    result = kernel.run("try:\n    robot.fail()\nexcept ValueError as e:\n    print('caught', e)")
    assert result.error is None
    assert "caught bad arg" in result.output


def test_stop_ends_the_cell(kernel):
    result = kernel.run("robot.stop(); print('unreachable')")
    assert result.stopped is True
    assert "unreachable" not in result.output


def test_cell_exception_is_reported_not_fatal(kernel):
    result = kernel.run("1 / 0")
    assert result.error is not None
    assert "ZeroDivisionError" in result.error
    # the worker survives: a later cell still runs
    assert kernel.run("print('alive')").error is None


def test_open_outside_workspace_is_blocked(kernel):
    result = kernel.run("open('/etc/passwd')")
    assert result.error is not None
    assert "workspace" in result.error


def test_open_inside_workspace_is_allowed(kernel):
    result = kernel.run("open('note.txt', 'w').write('hi'); print('wrote')")
    assert result.error is None
    assert "wrote" in result.output
    assert (kernel.workspace / "note.txt").read_text() == "hi"


def test_import_outside_allowlist_is_blocked(kernel):
    result = kernel.run("import socket")
    assert result.error is not None
    assert "not available in cells" in result.error


def test_import_on_allowlist_is_allowed(kernel):
    result = kernel.run("import json; print(json.dumps({'a': 1}))")
    assert result.error is None
    assert '{"a": 1}' in result.output


def test_sandbox_note_is_reported_truthfully(kernel):
    kernel.run("pass")  # forces a worker start
    note = kernel.sandbox_note
    assert "landlock" in note and "seccomp" in note
    # On a kernel without these features the note says so rather than claiming enforcement.
    assert any(word in note for word in ("ABI", "not available", "skipped", "failed", "unsupported"))
