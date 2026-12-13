"""``hiagent serve``: the resident episode HTTP service, offline.

The agent's model is ``echo``, driven by a Python ``responder`` callable that cannot cross HTTP/JSON,
so the tests split by layer:

* The HTTP layer (``POST /episodes``, ``DELETE /episodes/<id>``, concurrency, ``include_events``) is
  tested against a real :class:`~hiagent.serve.EpisodeServer` with ``drive_agent_over_mcp`` replaced
  by a controllable stub, so routing / JSON / cancel registry / threading are exercised without a
  model or an MCP server.
* ``result_to_json`` is tested directly for the field set and the image/events switches.

The agent-driving core (``build_and_run`` over in-process tools, on the ``echo`` backend) is already
covered end to end by test_bench.py; here we only assert the serve module re-exposes it and keeps the
run-identity config intact.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from hiagent import serve as serve_mod
from hiagent.run import RunResult
from hiagent.serve import EpisodeServer, result_to_json
from hiagent.types import Usage


def _post(url, obj, timeout=10.0):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def _delete(url, timeout=10.0):
    req = urllib.request.Request(url, method="DELETE")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def _result(answer="done", stop_reason="finished", **kw):
    fields = {"usage": Usage(requests=1), "latency_s": 0.5, "cost_usd": None, "steps": 2,
              "events": [{"t": "call"}],
              "summary": {"finish": {"summary": "done", "outcome": "success"}}}
    fields.update(kw)  # let a test override any field (e.g. summary) without colliding
    return RunResult(answer=answer, stop_reason=stop_reason, **fields)


@pytest.fixture
def server(monkeypatch):
    """A running EpisodeServer; yields (base_url, set_driver, srv).

    ``set_driver`` swaps ``drive_agent_over_mcp``; ``srv`` is the in-process server object, so a test
    can read its live episode registry (``srv._episodes``) to find the id to cancel.
    """
    srv = EpisodeServer(("127.0.0.1", 0))
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def set_driver(fn):
        monkeypatch.setattr(serve_mod, "drive_agent_over_mcp", fn)

    try:
        yield base, set_driver, srv
    finally:
        srv.shutdown()
        srv.server_close()


def test_post_episode_returns_runresult_json(server):
    base, set_driver, _srv = server
    seen = {}

    def driver(mcp_url, instruction, *, config, limits=None, handle=None):
        seen.update(mcp_url=mcp_url, instruction=instruction, config=dict(config))
        return _result()

    set_driver(driver)
    status, body = _post(base + "/episodes", {
        "mcp_url": "http://127.0.0.1:1/mcp", "instruction": "stack the blocks",
        "config": {"agent": "rpent", "backend": "echo"}})
    assert status == 200
    assert seen["mcp_url"] == "http://127.0.0.1:1/mcp" and seen["instruction"] == "stack the blocks"
    assert body["id"] and body["answer"] == "done" and body["stop_reason"] == "finished"
    assert body["steps"] == 2 and body["usage"]["requests"] == 1
    assert set(body) >= {"id", "answer", "stop_reason", "usage", "latency_s", "cost_usd",
                         "steps", "summary"}
    # events withheld unless asked; images never present
    assert "events" not in body


def test_include_events_switch(server):
    base, set_driver, _srv = server
    set_driver(lambda *a, **k: _result())
    _, off = _post(base + "/episodes",
                   {"mcp_url": "u", "instruction": "x", "config": {"agent": "rpent"}})
    _, on = _post(base + "/episodes",
                  {"mcp_url": "u", "instruction": "x", "config": {"agent": "rpent"},
                   "include_events": True})
    assert "events" not in off
    assert on["events"] == [{"t": "call"}]


def test_post_needs_mcp_url_and_agent(server):
    base, set_driver, _srv = server
    set_driver(lambda *a, **k: _result())
    with pytest.raises(urllib.error.HTTPError) as e1:
        _post(base + "/episodes", {"instruction": "x", "config": {"agent": "rpent"}})
    assert e1.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as e2:
        _post(base + "/episodes", {"mcp_url": "u", "config": {}})
    assert e2.value.code == 400


def test_unknown_agent_is_a_400(server):
    base, set_driver, _srv = server

    def driver(*a, **k):
        raise ValueError("unknown agent 'nope'")

    set_driver(driver)
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(base + "/episodes",
              {"mcp_url": "u", "instruction": "x", "config": {"agent": "nope"}})
    assert e.value.code == 400


def test_delete_cancels_a_running_episode(server):
    base, set_driver, _srv = server
    started = threading.Event()
    cancelled = {}

    def driver(mcp_url, instruction, *, config, limits=None, handle=None):
        started.set()
        # Block until the handle is cancelled from the DELETE, like a real run's loop would.
        for _ in range(200):
            if handle is not None and handle._cancel.cancelled:
                cancelled["yes"] = True
                return _result(answer="", stop_reason="cancelled")
            time.sleep(0.01)
        return _result()

    set_driver(driver)
    out: dict = {}

    def post():
        out["status"], out["body"] = _post(base + "/episodes",
            {"mcp_url": "u", "instruction": "x", "config": {"agent": "rpent"}}, timeout=15)

    t = threading.Thread(target=post, daemon=True)
    t.start()
    assert started.wait(5)
    # The POST is in flight; the server registered exactly one episode. Read its id in-process.
    for _ in range(200):
        ids = list(_srv._episodes)
        if ids:
            break
        time.sleep(0.01)
    assert len(ids) == 1
    status, body = _delete(f"{base}/episodes/{ids[0]}")
    assert status == 200 and body["cancelled"] is True
    t.join(10)
    assert cancelled.get("yes") and out["body"]["stop_reason"] == "cancelled"


def test_run_failure_is_a_500_and_logs_a_traceback(server, capfd):
    base, set_driver, _srv = server

    def driver(*a, **k):
        raise RuntimeError("boom in the run")

    set_driver(driver)
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(base + "/episodes",
              {"mcp_url": "u", "instruction": "x", "config": {"agent": "rpent"}})
    assert e.value.code == 500
    # The response body carries only type+message; the server-side log carries the full traceback.
    body = json.loads(e.value.read())
    assert body["error"] == "RuntimeError: boom in the run"
    assert "Traceback" not in body["error"]
    err = capfd.readouterr().err
    assert "Traceback (most recent call last)" in err and "boom in the run" in err


def test_delete_unknown_episode_is_404(server):
    base, _, _srv = server
    with pytest.raises(urllib.error.HTTPError) as e:
        _delete(base + "/episodes/does-not-exist")
    assert e.value.code == 404


def test_two_sessions_do_not_share_state(server):
    base, set_driver, _srv = server
    # Each session should see only its own mcp_url / instruction.
    def driver(mcp_url, instruction, *, config, limits=None, handle=None):
        time.sleep(0.05)
        return _result(answer=instruction, summary={"mcp": mcp_url})

    set_driver(driver)
    results: dict = {}

    def one(tag):
        _, body = _post(base + "/episodes",
                        {"mcp_url": f"mcp-{tag}", "instruction": f"task-{tag}",
                         "config": {"agent": "rpent"}}, timeout=15)
        results[tag] = body

    ts = [threading.Thread(target=one, args=(i,)) for i in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(15)
    assert results[0]["answer"] == "task-0" and results[0]["summary"]["mcp"] == "mcp-0"
    assert results[1]["answer"] == "task-1" and results[1]["summary"]["mcp"] == "mcp-1"
    assert results[0]["id"] != results[1]["id"]


def test_result_to_json_fields_and_image_echo():
    body = result_to_json(_result(), "ep1", include_events=False,
                          image_params={"image_max_side": 320, "image_quality": 70})
    assert body["id"] == "ep1" and "events" not in body
    assert body["image"] == {"image_max_side": 320, "image_quality": 70}
    assert body["usage"]["requests"] == 1
    assert "tool_stats" not in body  # omitted when empty (the common single-call case)
    with_events = result_to_json(_result(), "ep2", include_events=True)
    assert with_events["events"] == [{"t": "call"}]


def test_result_to_json_includes_tool_stats_when_present():
    stats = {"multi_tool_turns": 1, "tool_calls_executed": 3, "tool_calls_skipped": 2}
    body = result_to_json(_result(tool_stats=stats), "ep3")
    assert body["tool_stats"] == stats
