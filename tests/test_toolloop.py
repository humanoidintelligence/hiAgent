"""The shared tool-call pump for code-driven methods, driven by the echo backend.

A scripted echo responder plays the model: it issues a sequence of tool calls (a couple of
``ping`` calls, then ``finish``) and the pump routes each to a fake :class:`HostTool`. No model,
MCP server or robot. These cover the loop's own behaviour (routing, finish, budget, cancel,
unknown tool, nudge); the tier-B/C methods built on it have their own tests.
"""
from __future__ import annotations

from hiagent.agents._loop import run_tool_loop
from hiagent.backends.model.base import Session, Text, ToolBatch, ToolDef, Turn
from hiagent.backends.model.echo import EchoSession
from hiagent.tools.base import HostTool
from hiagent.types import Observation

OBS = Observation(instruction="demo")


class _RecordingTool(HostTool):
    """Records each call and echoes a canned reply; optionally reports failure."""

    def __init__(self, name: str, reply: str = "ok", fail: bool = False) -> None:
        self.definition = ToolDef(name=name, description="x", input_schema={"type": "object"})
        self.calls: list = []
        self._reply = reply
        self._fail = fail

    def call(self, arguments, observation):
        self.calls.append(arguments)
        return [Text(self._reply)], self._fail


class _FinishTool(HostTool):
    def __init__(self) -> None:
        self.definition = ToolDef(name="finish", description="done", input_schema={"type": "object"})

    def call(self, arguments, observation):
        return [Text("recorded")], False


def _session(script):
    """An EchoSession whose responder yields the scripted turns in order (a list of makers)."""
    steps = iter(script)

    def responder(session: EchoSession) -> Turn:
        make = next(steps)
        return make(session)

    return EchoSession("sys", [], responder)


def _call(name, args=None):
    return lambda s: s.new_call(name, args or {})


def _ended():
    return lambda s: Turn(kind="ended", stop="end_turn", text="thinking")


def test_loop_routes_calls_and_stops_on_finish():
    ping = _RecordingTool("ping")
    tools = {"ping": ping, "finish": _FinishTool()}
    session = _session([_call("ping", {"i": 1}), _call("ping", {"i": 2}),
                        _call("finish", {"summary": "all done", "outcome": "success"})])
    result = run_tool_loop(session, tools, [Text("go")], observation=OBS)
    assert result.stop_reason == "finished"
    assert result.answer == "all done"
    assert result.calls == 3
    assert ping.calls == [{"i": 1}, {"i": 2}]
    assert [e["tool"] for e in result.events] == ["ping", "ping", "finish"]


def test_loop_counts_usage_across_turns():
    tools = {"ping": _RecordingTool("ping"), "finish": _FinishTool()}
    session = _session([_call("ping"), _call("finish", {"summary": "s"})])
    result = run_tool_loop(session, tools, [Text("go")], observation=OBS)
    # The echo backend charges one request per turn; the loop sums them.
    assert result.usage.requests == 2


def test_loop_reports_unknown_tool_and_continues():
    tools = {"finish": _FinishTool()}
    session = _session([_call("nope", {}), _call("finish", {"summary": "s"})])
    result = run_tool_loop(session, tools, [Text("go")], observation=OBS)
    assert result.stop_reason == "finished"
    assert result.events[0] == {"event": "tool_call", "tool": "nope", "is_error": True}


def test_loop_nudges_after_an_ended_turn():
    tools = {"finish": _FinishTool()}
    session = _session([_ended(), _call("finish", {"summary": "s"})])
    result = run_tool_loop(session, tools, [Text("go")], observation=OBS)
    assert result.stop_reason == "finished"
    assert any(role == "nudge" for role, _ in session.transcript)


def test_loop_stops_on_call_budget():
    ping = _RecordingTool("ping")
    tools = {"ping": ping, "finish": _FinishTool()}
    session = _session([_call("ping"), _call("ping"), _call("ping"), _call("finish", {"summary": "s"})])
    result = run_tool_loop(session, tools, [Text("go")], observation=OBS, max_calls=2)
    assert result.stop_reason == "budget_exhausted"
    assert result.calls == 2


def test_loop_counts_nudges_toward_the_call_budget():
    """A model that only ever answers in text is nudged, and each nudge spends a round: the loop
    stops at ``max_calls`` instead of running until the wall clock (295 requests seen live)."""
    tools = {"finish": _FinishTool()}
    session = _session([_ended()] * 50)
    result = run_tool_loop(session, tools, [Text("go")], observation=OBS, max_calls=5)
    assert result.stop_reason == "budget_exhausted"
    assert result.calls == 0
    assert result.nudges == 5
    assert result.usage.requests == 6  # the first turn plus five nudged ones


def test_loop_stops_when_cancelled():
    class Cancel:
        cancelled = False

    cancel = Cancel()

    class CancelOnCall(_RecordingTool):
        def call(self, arguments, observation):
            cancel.cancelled = True
            return super().call(arguments, observation)

    tools = {"ping": CancelOnCall("ping"), "finish": _FinishTool()}
    session = _session([_call("ping"), _call("ping"), _call("finish", {"summary": "s"})])
    result = run_tool_loop(session, tools, [Text("go")], observation=OBS, cancel=cancel)
    assert result.stop_reason == "cancelled"


def test_loop_requires_a_finish_tool():
    import pytest
    with pytest.raises(ValueError, match="needs a 'finish' tool"):
        run_tool_loop(_session([]), {"ping": _RecordingTool("ping")}, [Text("go")], observation=OBS)


class _BatchingSession(Session):
    """A fake backend that reports multi-call stats and skip events, like the real backends do.

    ``script`` is a list of turns; a turn may be a single :class:`Turn` or a list of Turns that
    stands for one model reply holding several tool calls. The session exposes a batch's calls one
    at a time and, on a batch, counts them the way :class:`~hiagent.backends.model.base.ToolBatch`
    does, so the loop's draining of ``tool_stats``/``skip_events`` is exercised without a network.
    """

    def __init__(self, script):
        self.batch = ToolBatch()
        self._script = iter(script)
        self._queue: list[Turn] = []

    def _next_reply(self):
        reply = next(self._script)
        turns = reply if isinstance(reply, list) else [reply]
        if turns and turns[0].kind == "tool_call":
            entries = [{"id": t.call_id, "name": t.name, "turn": t} for t in turns]
            first = self.batch.start(entries)
            self._queue = [e["turn"] for e in entries[1:]]
            return first["turn"]
        return turns[0]

    def begin(self, parts):
        return self._next_reply()

    def answer(self, call_id, parts, is_error=False):
        self.batch.mark_executed()
        if is_error:
            self.batch.skip_rest("prior call in the same turn failed")
            self._queue = []
            return self._next_reply()
        if self._queue:
            return self._queue.pop(0)
        return self._next_reply()

    def nudge(self, parts):
        return self._next_reply()

    def tool_stats(self):
        return self.batch.stats()

    def skip_events(self):
        return self.batch.drain_events()

    def cancel_pending_batch(self, reason):
        self.batch.skip_rest(reason)
        self._queue = []


def _tc(call_id, name="ping", args=None):
    return Turn(kind="tool_call", call_id=call_id, name=name, arguments=args or {})


def test_loop_runs_a_batch_in_order_and_counts_it():
    ping = _RecordingTool("ping")
    tools = {"ping": ping, "finish": _FinishTool()}
    session = _BatchingSession([[_tc("a", args={"i": 1}), _tc("b", args={"i": 2})],
                               _tc("c", args={"i": 3}),
                               _tc("f", name="finish", args={"summary": "done"})])
    result = run_tool_loop(session, tools, [Text("go")], observation=OBS)
    assert result.stop_reason == "finished"
    assert ping.calls == [{"i": 1}, {"i": 2}, {"i": 3}]  # the batch ran in order
    # a, b, c are answered back to the model; finish ends the loop without an answer, so it is
    # not counted executed. One of the four turns held several calls.
    assert result.tool_stats == {"multi_tool_turns": 1, "tool_calls_executed": 3,
                                 "tool_calls_skipped": 0}


def test_loop_records_skip_events_when_a_batch_call_errors():
    fail = _RecordingTool("ping", fail=True)
    tools = {"ping": fail, "finish": _FinishTool()}
    session = _BatchingSession([[_tc("a"), _tc("b"), _tc("c")],
                               _tc("f", name="finish", args={"summary": "done"})])
    result = run_tool_loop(session, tools, [Text("go")], observation=OBS)
    assert result.tool_stats["tool_calls_executed"] == 1  # only the errored call a was answered
    assert result.tool_stats["tool_calls_skipped"] == 2  # b and c
    skips = [e for e in result.events if e["event"] == "tool_skipped"]
    assert len(skips) == 2 and all("failed" in e["reason"] for e in skips)


def test_loop_skips_leftover_batch_calls_when_finishing():
    # finish arrives mid-batch: the calls queued after it never run and are counted skipped.
    tools = {"ping": _RecordingTool("ping"), "finish": _FinishTool()}
    session = _BatchingSession([[_tc("f", name="finish", args={"summary": "done"}),
                                 _tc("b"), _tc("c")]])
    result = run_tool_loop(session, tools, [Text("go")], observation=OBS)
    assert result.stop_reason == "finished"
    assert result.tool_stats["tool_calls_skipped"] == 2
    skips = [e for e in result.events if e["event"] == "tool_skipped"]
    assert len(skips) == 2 and all("finished" in e["reason"] for e in skips)
