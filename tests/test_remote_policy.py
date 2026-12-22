"""``HiAgentPolicy`` remote mode, over the real hiRobot MCP stack.

The LIBERO EGL constraint makes thread affinity a *correctness* requirement, not an optimization:
hiBench measured (2026-12-11) that a robot call made off the simulator's thread returns ok over HTTP
but renders a wrong frame, silently. So remote mode drives hiRobot's :class:`CallerThreadExecutor`
and background :func:`start_mcp`: the executor is created on the rollout thread and every robot call
runs there, while the ``POST /episodes`` blocks on another thread.

These tests use a real toy ``hirobot`` robot and the real ``start_mcp`` server, with an in-process
fake ``hiagent serve`` that connects back over MCP (``connect_mcp``) from its own HTTP-handler thread
and calls a tool. The assertion is by *thread identity* (which threads touched the robot), not by
return code — a wrong-thread call would still return ok. This mirrors hiBench's own
``tests/test_remote_policy.py`` agent case.

Needs hibench (Policy base / SelfReport) and hirobot[mcp]; skipped otherwise. No model, no simulator.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("hibench")
pytest.importorskip("hirobot.mcp")

from _glue import load_glue
from hirobot import make_robot

HiAgentPolicy = load_glue().HiAgentPolicy

TOY_CFG = {
    "assembly": {"name": "cell", "parts": {
        "body": {"from": "body/ur/ur5e", "overrides": {"driver": {"type": "toy"}}},
        "scene": {"device": "camera", "width": 64, "height": 48, "driver": {"type": "array"}}}},
    "safety": {"max_joint_step": 0.5},
    "mcp": {"tools": ["observe", "act"], "max_steps": 5},
}


def _toy_robot_recording(threads: set[int]):
    """A toy hirobot whose robot calls record the thread they run on (observe + claim cover both the
    direct and the commander paths through RobotTools)."""
    robot = make_robot(TOY_CFG)
    for name in ("get_observation", "claim", "reset"):
        orig = getattr(robot, name)

        def wrap(*a, _orig=orig, **k):
            threads.add(threading.get_ident())
            return _orig(*a, **k)

        setattr(robot, name, wrap)
    return robot


def _toy_robot_done():
    """A toy hirobot that reports ``done`` (the referee ended the episode). ``done`` is a read-only
    property on RobotAssembly, so override it via a __class__ subclass; everything else is the real
    robot, so connect/reset and the MCP stack still work."""
    robot = make_robot(TOY_CFG)
    done_cls = type("_DoneRobot", (type(robot),), {"done": property(lambda self: True)})
    robot.__class__ = done_cls
    return robot


# A fake ``hiagent serve``: its POST handler (on an HTTP-server thread, not the rollout thread)
# connects back to the MCP url and calls a tool, then returns a RunResult. This is the part that
# would render a wrong frame if the call were not routed to the owner thread.
_FINISH_SUCCESS = {"finish": {"summary": "done", "outcome": "success"}}


def _make_agent_server(record: dict, stop_reason: str = "finished", answer: str = "done",
                       summary=_FINISH_SUCCESS):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            record["config"] = req.get("config")
            record["handler_thread"] = threading.get_ident()
            from hiagent.tools.mcp import connect_mcp
            client, host = connect_mcp(req["mcp_url"])
            try:
                record["tool_names"] = [t.definition.name for t in host]
                r = client.call("get_observation", {})
                record["obs_ok"] = not getattr(r, "is_error", False)
            finally:
                client.close()
            self._send({"id": "ep-1", "answer": answer, "stop_reason": stop_reason,
                        "usage": {"requests": 1}, "latency_s": 0.1, "cost_usd": None,
                        "steps": 1, "summary": summary,
                        "claimed_success": True})

        def do_DELETE(self):
            self._send({"id": self.path.rsplit("/", 1)[-1], "cancelled": True})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


class _Episode:
    instruction = "do the thing"
    seed = 7
    trial = 0
    max_wall_s = 60

    class task:
        task_id = 0


@pytest.fixture
def agent_server():
    record: dict = {}
    srv, url = _make_agent_server(record)
    try:
        yield url, record
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def agent_server_no_finish():
    """An agent that ends without ``finish`` (``no_finish``) — e.g. the referee ended the episode
    under the agent while it still had budget. No answer and no finish summary, so the reported
    stop_reason is what surfaces in the SelfReport summary (the ``said`` fallback chain)."""
    record: dict = {}
    srv, url = _make_agent_server(record, stop_reason="no_finish", answer="", summary=None)
    try:
        yield url, record
    finally:
        srv.shutdown()
        srv.server_close()


def test_remote_rollout_keeps_all_robot_calls_on_the_rollout_thread(agent_server):
    endpoint, record = agent_server
    touched: set[int] = set()
    robot = _toy_robot_recording(touched)
    policy = HiAgentPolicy(agent="rpent", backend="claude", endpoint=endpoint)

    rollout_thread = threading.get_ident()
    report = policy.rollout(robot, _Episode())

    # The agent reached the robot over MCP ...
    assert record.get("obs_ok") is True
    assert "get_observation" in record.get("tool_names", [])
    # ... from a handler thread that is NOT the rollout thread ...
    assert record["handler_thread"] != rollout_thread
    # ... yet every actual robot call ran on the rollout thread (the EGL-correct one), none on the
    # MCP server's or the POST handler's threads. A wrong frame would be produced silently without
    # this, so the assertion is by thread identity, not by return code.
    assert touched == {rollout_thread}, touched
    # The run's identity config crossed to the server; the endpoint (a location) did not.
    assert record["config"]["agent"] == "rpent" and "endpoint" not in record["config"]
    # The episode id (t{task_id}-r{trial}) travels in the config, so the serve side's backend sends
    # it as X-Episode-Id and a recorder can join model calls to hiBench's (task_id, trial) rows.
    assert record["config"]["episode_id"] == "t0-r0"
    assert report.success is True
    # The self-report folds usage/steps into the summary (SelfReport has no structured field for
    # them, and they were silently dropped before). The answer still leads the string.
    assert report.summary.startswith("done")
    assert "steps=1" in report.summary and "requests=1" in report.summary


def test_remote_episode_over_when_referee_ends_the_episode(agent_server_no_finish):
    # Remote mode must normalize stop_reason the same way the in-process path does
    # (test_bench.py::test_episode_over_when_referee_ends_the_episode): when the referee ended the
    # episode (robot done) and the agent neither finished nor was cancelled, the end outranks the
    # agent loop's own reason, so the self-report reads ``episode_over`` rather than ``no_finish``.
    endpoint, _ = agent_server_no_finish
    robot = _toy_robot_done()
    assert robot.done is True
    policy = HiAgentPolicy(agent="rpent", backend="claude", endpoint=endpoint)

    report = policy.rollout(robot, _Episode())

    # The in-process path would have shown ``episode_over`` here; remote must agree. Without the fix
    # the agent loop's ``no_finish`` leaked through unchanged.
    assert "no_finish" not in report.summary
    assert "episode_over" in report.summary


def test_remote_mode_is_selected_only_with_an_endpoint():
    # No endpoint -> in-process mode; with endpoint -> remote. endpoint is a location, not identity.
    assert HiAgentPolicy(agent="rpent").options.get("endpoint") is None
    p = HiAgentPolicy(agent="rpent", endpoint="http://x")
    assert p.options["endpoint"] == "http://x"
    assert "endpoint" not in p.identity_options
    assert p.location == {"endpoint": "http://x"}


def test_episode_id_is_task_and_trial():
    glue = load_glue()

    class Ep:
        trial = 3

        class task:
            task_id = 12

    assert glue._episode_id(Ep()) == "t12-r3"
    assert glue._with_episode_id({"agent": "rpent"}, Ep())["episode_id"] == "t12-r3"
    # An explicit id in the config wins; a missing task or trial leaves the config unchanged.
    assert glue._with_episode_id({"episode_id": "mine"}, Ep())["episode_id"] == "mine"

    class NoTrial:
        class task:
            task_id = 1

    assert glue._episode_id(NoTrial()) is None
    assert "episode_id" not in glue._with_episode_id({"agent": "rpent"}, NoTrial())


def test_in_process_rollout_passes_episode_id(monkeypatch):
    glue = load_glue()
    seen: dict = {}

    def fake_run_on_robot(robot, instruction, *, config, limits=None, handle=None):
        seen.update(config)
        from hiagent.run import RunResult
        from hiagent.types import Usage
        return RunResult(answer="ok", stop_reason="finished", usage=Usage(), latency_s=0.0)

    monkeypatch.setattr(glue, "run_on_robot", fake_run_on_robot)
    robot = make_robot(TOY_CFG)
    HiAgentPolicy(agent="rpent", backend="echo").rollout(robot, _Episode())
    assert seen["episode_id"] == "t0-r0" and seen["agent"] == "rpent"
