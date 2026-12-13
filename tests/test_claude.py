"""The Claude backend with a fake SDK client: request shape, conversation, recovery."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

anthropic = pytest.importorskip("anthropic")
httpx = pytest.importorskip("httpx")

from hiagent.backends.model.base import Image, Text, ToolDef
from hiagent.backends.model.claude import ClaudeBackend
from hiagent.types import AgentError

TOOL = ToolDef("robot_act", "act", {"type": "object"}, strict=True)


def message(stop="tool_use", content=None, **usage):
    if content is None:
        content = [{"type": "thinking", "thinking": "hm", "signature": "s"},
                   {"type": "tool_use", "id": "tu_1", "name": "robot_act", "input": {"a": 1}}]
    return SimpleNamespace(content=content, stop_reason=stop, model="claude-opus-5-5",
                           usage=SimpleNamespace(input_tokens=usage.get("i", 10),
                                                 output_tokens=usage.get("o", 5),
                                                 cache_read_input_tokens=0,
                                                 cache_creation_input_tokens=3),
                           context_management=None)


class FakeStream:
    def __init__(self, result):
        self.result = result

    def __enter__(self):
        if isinstance(self.result, BaseException):
            raise self.result
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(())

    def get_final_message(self):
        return self.result


class FakeClient:
    def __init__(self, *results):
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self.stream))

    def stream(self, **params):
        self.calls.append(params)
        return FakeStream(self.results.pop(0))


def backend(*results, **config):
    client = FakeClient(*results)
    return ClaudeBackend({"client": client, "network_backoff_s": 0, "overload_backoff_s": 0,
                          **config}), client


def test_request_shape_and_tool_call():
    b, client = backend(message())
    session = b.open("system text", [TOOL])
    turn = session.begin([Text("hello"), Image(b"png")])
    assert turn.kind == "tool_call" and turn.name == "robot_act" and turn.arguments == {"a": 1}
    assert turn.usage.input_tokens == 10 and turn.usage.cache_creation_input_tokens == 3
    params = client.calls[0]
    assert params["model"] == "claude-opus-5-5" and params["max_tokens"] == 32000
    assert params["thinking"] == {"type": "adaptive"}
    assert params["output_config"] == {"effort": "medium"}
    assert params["tools"][0]["strict"] is True
    assert params["tool_choice"]["disable_parallel_tool_use"] is True
    assert params["system"][0]["cache_control"] == {"type": "ephemeral"}
    edit = params["context_management"]["edits"][0]
    assert edit["type"] == "clear_tool_uses_20250919" and edit["keep"]["value"] == 8
    assert params["betas"] == ["context-management-2025-06-27"]
    assert params["messages"][0]["content"][1]["source"]["media_type"] == "image/png"


def test_answer_keeps_assistant_content_and_marks_errors():
    b, client = backend(message(), message())
    session = b.open("s", [TOOL])
    session.begin([Text("x")])
    session.answer("tu_1", [Text("bad")], is_error=True)
    messages = client.calls[1]["messages"]
    assert messages[1]["role"] == "assistant" and messages[1]["content"][0]["type"] == "thinking"
    result = messages[2]["content"][0]
    assert result["tool_use_id"] == "tu_1" and result["is_error"] is True
    with pytest.raises(AgentError):
        session.answer("tu_unknown", [Text("x")])


def test_tool_result_images_stay_inline_by_default():
    b, client = backend(message(), message())
    session = b.open("s", [TOOL])
    session.begin([Text("x")])
    session.answer("tu_1", [Text("saw this"), Image(b"jpg", media_type="image/jpeg")])
    sent = client.calls[1]["messages"]
    # One user message: the tool_result holds both the text and the image (native API default).
    result = sent[2]
    assert result["role"] == "user" and len(result["content"]) == 1
    types = [blk["type"] for blk in result["content"][0]["content"]]
    assert types == ["text", "image"]


def test_tool_result_images_moved_after_when_configured():
    b, client = backend(message(), message(), tool_result_images="after")
    session = b.open("s", [TOOL])
    session.begin([Text("x")])
    session.answer("tu_1", [Text("saw this"), Image(b"jpg", media_type="image/jpeg")])
    sent = client.calls[1]["messages"]
    # The tool_result keeps only text; the image rides a following user message.
    result = sent[2]["content"][0]
    assert result["type"] == "tool_result"
    assert [blk["type"] for blk in result["content"]] == ["text"]
    follow = sent[3]
    assert follow["role"] == "user"
    assert [blk["type"] for blk in follow["content"]] == ["text", "image"]
    assert follow["content"][1]["source"]["media_type"] == "image/jpeg"


def test_image_only_tool_result_keeps_a_placeholder_when_moved():
    b, client = backend(message(), message(), tool_result_images="after")
    session = b.open("s", [TOOL])
    session.begin([Text("x")])
    session.answer("tu_1", [Image(b"jpg", media_type="image/jpeg")])
    result = client.calls[1]["messages"][2]["content"][0]
    # A tool_result may not be empty: a text placeholder stands in, the image goes to the next message.
    assert [blk["type"] for blk in result["content"]] == ["text"]
    assert client.calls[1]["messages"][3]["content"][-1]["type"] == "image"


def _parallel_reply():
    return [{"type": "tool_use", "id": "tu_a", "name": "robot_act", "input": {"a": 1}},
            {"type": "tool_use", "id": "tu_b", "name": "robot_act", "input": {"b": 2}}]


def test_parallel_tool_calls_run_in_order():
    b, client = backend(message(content=_parallel_reply()), message(stop="end_turn", content=[]))
    session = b.open("s", [TOOL])
    turn = session.begin([Text("x")])
    # The first call is exposed; the reply no longer raises unexpected_stop_reason.
    assert turn.kind == "tool_call" and turn.call_id == "tu_a"
    # Answering it exposes the second without a new request (still one stream call so far).
    turn2 = session.answer("tu_a", [Text("done a")])
    assert turn2.kind == "tool_call" and turn2.call_id == "tu_b" and turn2.arguments == {"b": 2}
    assert len(client.calls) == 1
    # Answering the second drains the batch: now the next request goes out, with both results
    # in the single user message that follows the assistant's tool_use blocks.
    turn3 = session.answer("tu_b", [Text("done b")])
    assert turn3.kind == "ended"
    assert len(client.calls) == 2
    content = client.calls[1]["messages"][2]["content"]
    by_id = {blk["tool_use_id"]: blk for blk in content}
    assert set(by_id) == {"tu_a", "tu_b"}
    assert by_id["tu_a"]["content"][0]["text"] == "done a"
    assert by_id["tu_b"]["content"][0]["text"] == "done b"
    assert not by_id["tu_a"].get("is_error") and not by_id["tu_b"].get("is_error")
    assert session.tool_stats() == {"multi_tool_turns": 1, "tool_calls_executed": 2,
                                    "tool_calls_skipped": 0}


def test_parallel_tool_calls_error_skips_rest():
    # When the first call errors, the second is not run: it is answered as an error stub in the same
    # following user message, counted skipped, and a skip event records why.
    b, client = backend(message(content=_parallel_reply()), message(stop="end_turn", content=[]))
    session = b.open("s", [TOOL])
    session.begin([Text("x")])
    turn = session.answer("tu_a", [Text("boom")], is_error=True)
    assert turn.kind == "ended"
    content = client.calls[1]["messages"][2]["content"]
    by_id = {blk["tool_use_id"]: blk for blk in content}
    assert by_id["tu_a"]["is_error"] is True
    assert by_id["tu_b"]["is_error"] is True
    assert "not executed" in by_id["tu_b"]["content"][0]["text"]
    assert session.tool_stats() == {"multi_tool_turns": 1, "tool_calls_executed": 1,
                                    "tool_calls_skipped": 1}
    events = session.skip_events()
    assert len(events) == 1 and events[0]["tool"] == "robot_act"
    assert events[0]["event"] == "tool_skipped" and "failed" in events[0]["reason"]


def test_max_tokens_cut_call_is_answered_not_executed():
    cut = message(stop="max_tokens")
    b, client = backend(cut, message())
    session = b.open("s", [TOOL])
    assert session.begin([Text("x")]).kind == "ended"
    session.nudge([Text("continue")])
    nudge = client.calls[1]["messages"][2]["content"][0]
    assert nudge["type"] == "tool_result" and nudge["is_error"] is True


def test_refusal_is_policy_error():
    b, _ = backend(message(stop="refusal", content=[]))
    with pytest.raises(AgentError) as info:
        b.open("s", [TOOL]).begin([Text("x")])
    assert info.value.category == "policy" and info.value.code == "model_refusal"


def _status_error(status):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, request=request)
    return anthropic.APIStatusError("err", response=response, body=None)


def test_network_and_overload_are_retried():
    conn = anthropic.APIConnectionError(request=httpx.Request("POST", "https://x"))
    b, client = backend(conn, _status_error(529), _status_error(500), message())
    turn = b.open("s", [TOOL]).begin([Text("x")])
    assert turn.kind == "tool_call" and turn.usage.requests == 4
    assert len(client.calls) == 4


def test_retries_exhausted_and_auth_errors_fail():
    b, _ = backend(*[_status_error(503)] * 3, network_continuations=2)
    with pytest.raises(AgentError) as info:
        b.open("s", [TOOL]).begin([Text("x")])
    assert info.value.code == "network_continuations_exhausted"
    assert info.value.category == "infrastructure"

    b, client = backend(_status_error(401))
    with pytest.raises(AgentError) as info:
        b.open("s", [TOOL]).begin([Text("x")])
    assert info.value.code == "messages_request_failed" and len(client.calls) == 1


def test_closed_session_cancels():
    b, _ = backend(message())
    session = b.open("s", [TOOL])
    session.close()
    with pytest.raises(AgentError) as info:
        session.begin([Text("x")])
    assert info.value.code == "cancelled"


def test_unknown_setting_and_preflight(monkeypatch):
    with pytest.raises(ValueError):
        ClaudeBackend({"modle": "x"})
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert any("ANTHROPIC_API_KEY" in p for p in ClaudeBackend({}).preflight())
    # Either credential satisfies preflight: ANTHROPIC_API_KEY, or ANTHROPIC_AUTH_TOKEN (gateway).
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert ClaudeBackend({}).preflight() == []
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok")
    assert ClaudeBackend({}).preflight() == []
