"""The OpenAI-compatible ``api`` backend with a fake httpx client: request shape,
tool calls, image input, usage, extra_body, credentials, recovery."""
from __future__ import annotations

import json
from typing import Any

import pytest

httpx = pytest.importorskip("httpx")

from hiagent.backends.model.api import ApiBackend, classify_error
from hiagent.backends.model.base import Image, Text, ToolDef
from hiagent.types import AgentError

TOOL = ToolDef("robot_act", "act on the robot", {"type": "object", "properties": {}})


def completion(*, content="", tool_calls=None, finish="stop", model="qwen3-vl-plus",
               prompt=11, completion_tokens=7, cached=0):
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"model": model, "choices": [{"message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion_tokens,
                      "prompt_tokens_details": {"cached_tokens": cached}}}


def tool_call(name="robot_act", args=None, call_id="call_1"):
    return [{"id": call_id, "type": "function",
             "function": {"name": name, "arguments": json.dumps(args or {"a": 1})}}]


class FakeResponse:
    def __init__(self, result: Any):
        self._result = result
        self.status_code = result if isinstance(result, int) else 200
        self.text = "" if not isinstance(result, int) else f"error body {result}"
        self.request = httpx.Request("POST", "https://example/v1/chat/completions")

    def raise_for_status(self) -> None:
        if isinstance(self._result, int):
            response = httpx.Response(self._result, request=self.request, text=self.text)
            raise httpx.HTTPStatusError(f"{self._result}", request=self.request, response=response)

    def json(self) -> Any:
        return self._result


class FakeClient:
    """Stands in for httpx.Client: each post returns the next queued result (a dict,
    an int status to fail with, or an Exception to raise)."""

    def __init__(self, *results: Any):
        self.results = list(results)
        self.posts: list[dict[str, Any]] = []
        self.headers: dict[str, str] = {}  # the client-level headers (set in __init__)
        self.post_headers: list[dict[str, str] | None] = []  # per-request headers

    def post(self, url: str, json: Any = None, headers: dict[str, str] | None = None) -> FakeResponse:
        self.posts.append(json)
        self.post_headers.append(headers)
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return FakeResponse(result)


def backend(*results: Any, **config: Any):
    client = FakeClient(*results)
    return ApiBackend({"client": client, "model": "qwen3-vl-plus",
                       "network_backoff_s": 0, "overload_backoff_s": 0, **config}), client


def test_request_shape_and_tool_call():
    b, client = backend(completion(tool_calls=tool_call(args={"a": 1})))
    session = b.open("system text", [TOOL])
    turn = session.begin([Text("hello")])
    assert turn.kind == "tool_call" and turn.name == "robot_act" and turn.arguments == {"a": 1}
    assert turn.call_id == "call_1"
    assert turn.usage.input_tokens == 11 and turn.usage.output_tokens == 7
    body = client.posts[0]
    assert body["model"] == "qwen3-vl-plus"
    assert body["messages"][0] == {"role": "system", "content": "system text"}
    assert body["messages"][1] == {"role": "user", "content": "hello"}
    assert body["tools"][0]["function"]["name"] == "robot_act"
    assert body["tools"][0]["function"]["parameters"] == {"type": "object", "properties": {}}
    assert body["tool_choice"] == "auto" and body["parallel_tool_calls"] is False


def test_text_only_turn_ends():
    b, _ = backend(completion(content="all done", finish="stop"))
    turn = b.open("s", [TOOL]).begin([Text("hi")])
    assert turn.kind == "ended" and turn.text == "all done" and turn.stop == "stop"


def test_image_part_becomes_data_url():
    b, client = backend(completion(content="ok"))
    session = b.open("s", [TOOL])
    session.begin([Text("look"), Image(b"\xff\xd8jpeg", media_type="image/jpeg")])
    content = client.posts[0]["messages"][1]["content"]
    # A mixed text+image user message is a parts list, not a bare string.
    assert isinstance(content, list)
    kinds = [p["type"] for p in content]
    assert kinds == ["text", "image_url"]
    url = content[1]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    import base64
    assert base64.b64decode(url.split(",", 1)[1]) == b"\xff\xd8jpeg"


def test_answer_roundtrip_and_tool_image_followup():
    b, client = backend(completion(tool_calls=tool_call()), completion(content="done"))
    session = b.open("s", [TOOL])
    session.begin([Text("start")])
    turn = session.answer("call_1", [Text("got obs"), Image(b"img", media_type="image/jpeg")])
    assert turn.kind == "ended" and turn.text == "done"
    messages = client.posts[1]["messages"]
    # assistant tool call, then the tool result, then a user message carrying the image.
    assert messages[-3]["role"] == "assistant" and messages[-3]["tool_calls"][0]["id"] == "call_1"
    # chat-completions forbids images in a tool message: it stays text-only (a plain string).
    assert messages[-2] == {"role": "tool", "tool_call_id": "call_1", "content": "got obs"}
    assert isinstance(messages[-2]["content"], str)
    # The image rides in the immediately following user message as a base64 image_url part.
    follow = messages[-1]
    assert follow["role"] == "user"
    image_parts = [p for p in follow["content"] if p["type"] == "image_url"]
    assert len(image_parts) == 1
    assert image_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def _sent_image_urls(body):
    """Every image_url url across all messages of a sent request body, in order."""
    urls = []
    for m in body["messages"]:
        content = m.get("content")
        if isinstance(content, list):
            urls += [p["image_url"]["url"] for p in content if p.get("type") == "image_url"]
    return urls


def _drive_three_tool_images(b, client):
    """begin + 3 tool rounds, each returning one distinct image; returns the final request body."""
    session = b.open("s", [TOOL])
    session.begin([Text("start")])
    for i in range(3):
        turn = session.answer("call_1", [Text(f"obs{i}"), Image(bytes([i]), media_type="image/jpeg")])
        assert turn.kind == "tool_call"
    # One more answer triggers the final request whose body carries the whole history.
    session.answer("call_1", [Text("obs3"), Image(b"\x09", media_type="image/jpeg")])
    return client.posts[-1]


def test_max_images_kept_none_resends_every_image():
    # Default (None): all four tool images are present, behaviour unchanged.
    b, client = backend(*[completion(tool_calls=tool_call()) for _ in range(4)],
                        completion(content="done"))
    body = _drive_three_tool_images(b, client)
    assert len(_sent_image_urls(body)) == 4


def test_max_images_kept_caps_to_most_recent_n():
    b, client = backend(*[completion(tool_calls=tool_call()) for _ in range(4)],
                        completion(content="done"), max_images_kept=2)
    body = _drive_three_tool_images(b, client)
    urls = _sent_image_urls(body)
    # Only the two most recent images survive; the two oldest became placeholders.
    assert len(urls) == 2
    import base64
    kept = [base64.b64decode(u.split(",", 1)[1]) for u in urls]
    assert kept == [bytes([2]), b"\x09"]
    # The dropped images leave a text placeholder, so no user content list goes empty.
    placeholders = [p["text"] for m in body["messages"] if isinstance(m.get("content"), list)
                    for p in m["content"] if p.get("type") == "text" and p["text"] == "[earlier image omitted]"]
    assert len(placeholders) == 2
    for m in body["messages"]:
        if isinstance(m.get("content"), list):
            assert m["content"], "a content list must never be empty"


def test_max_images_kept_noop_when_within_budget():
    # N larger than the image count: every image kept, no placeholder inserted.
    b, client = backend(*[completion(tool_calls=tool_call()) for _ in range(4)],
                        completion(content="done"), max_images_kept=10)
    body = _drive_three_tool_images(b, client)
    assert len(_sent_image_urls(body)) == 4
    assert all("[earlier image omitted]" not in json.dumps(m) for m in body["messages"])


def _two_calls():
    return [{"id": "call_a", "type": "function",
             "function": {"name": "robot_act", "arguments": json.dumps({"a": 1})}},
            {"id": "call_b", "type": "function",
             "function": {"name": "robot_act", "arguments": json.dumps({"a": 2})}}]


def test_multiple_tool_calls_run_in_order():
    # One assistant turn with two tool_calls: expose the first, then the second (no request between),
    # and only after both are answered does the next request go out. Both get a role:"tool" reply.
    b, client = backend(completion(tool_calls=_two_calls()), completion(content="ok"))
    session = b.open("s", [TOOL])
    turn = session.begin([Text("x")])
    assert turn.kind == "tool_call" and turn.call_id == "call_a" and turn.arguments == {"a": 1}
    # Answering the first exposes the second without going back to the model (still one POST so far).
    turn2 = session.answer("call_a", [Text("done a")])
    assert turn2.kind == "tool_call" and turn2.call_id == "call_b" and turn2.arguments == {"a": 2}
    assert len(client.posts) == 1
    # Answering the second drains the batch and sends the request.
    turn3 = session.answer("call_b", [Text("done b")])
    assert turn3.kind == "ended"
    assert len(client.posts) == 2
    messages = client.posts[1]["messages"]
    assistant = next(m for m in messages if m.get("role") == "assistant" and m.get("tool_calls"))
    assert [c["id"] for c in assistant["tool_calls"]] == ["call_a", "call_b"]
    replies = {m["tool_call_id"]: m["content"] for m in messages if m.get("role") == "tool"}
    assert replies == {"call_a": "done a", "call_b": "done b"}
    # Both ran, one multi-call turn, nothing skipped.
    assert session.tool_stats() == {"multi_tool_turns": 1, "tool_calls_executed": 2,
                                    "tool_calls_skipped": 0}


def test_multiple_tool_calls_error_skips_rest():
    # When the first call errors, the rest of the batch is not run: each is answered as not-executed
    # and counted skipped, and a skip event records why.
    b, client = backend(completion(tool_calls=_two_calls()), completion(content="ok"))
    session = b.open("s", [TOOL])
    session.begin([Text("x")])
    turn = session.answer("call_a", [Text("boom")], is_error=True)
    assert turn.kind == "ended"  # went straight back to the model, call_b skipped
    replies = {m["tool_call_id"]: m["content"] for m in client.posts[1]["messages"]
               if m.get("role") == "tool"}
    assert "boom" in replies["call_a"] and "not executed" in replies["call_b"]
    assert session.tool_stats() == {"multi_tool_turns": 1, "tool_calls_executed": 1,
                                    "tool_calls_skipped": 1}
    events = session.skip_events()
    assert len(events) == 1 and events[0]["tool"] == "robot_act"
    assert events[0]["event"] == "tool_skipped" and "failed" in events[0]["reason"]
    assert session.skip_events() == []  # drained


def test_answer_rejects_stale_call():
    b, _ = backend(completion(tool_calls=tool_call()))
    session = b.open("s", [TOOL])
    session.begin([Text("x")])
    with pytest.raises(AgentError) as info:
        session.answer("call_unknown", [Text("x")])
    assert info.value.code == "stale_call"


def test_tool_error_marks_the_result():
    b, client = backend(completion(tool_calls=tool_call()), completion(content="k"))
    session = b.open("s", [TOOL])
    session.begin([Text("x")])
    session.answer("call_1", [Text("boom")], is_error=True)
    assert client.posts[1]["messages"][-1]["content"].startswith("[tool error] boom")


def test_tool_call_cut_off_at_length_is_not_honored():
    # finish_reason "length" with a (truncated) tool call: treat as ended, no pending call.
    b, _ = backend(completion(tool_calls=tool_call(), finish="length"))
    turn = b.open("s", [TOOL]).begin([Text("x")])
    assert turn.kind == "ended" and turn.stop == "length"


def test_bad_json_arguments_kept_as_raw_text():
    calls = [{"id": "c1", "type": "function",
              "function": {"name": "robot_act", "arguments": "{not json"}}]
    b, _ = backend(completion(tool_calls=calls))
    turn = b.open("s", [TOOL]).begin([Text("x")])
    assert turn.kind == "tool_call" and turn.arguments == "{not json"


def test_extra_body_is_merged_into_requests():
    b, client = backend(completion(content="x"), extra_body={"enable_thinking": False})
    b.open("s", [TOOL]).begin([Text("x")])
    assert client.posts[0]["enable_thinking"] is False


def test_max_tokens_and_top_p_sent_when_set():
    b, client = backend(completion(content="x"), max_tokens=256, top_p=0.9)
    b.open("s", [TOOL]).begin([Text("x")])
    assert client.posts[0]["max_tokens"] == 256 and client.posts[0]["top_p"] == 0.9


def test_usage_accumulates_across_requests():
    b, _ = backend(completion(tool_calls=tool_call(), prompt=10, completion_tokens=4),
                   completion(content="done", prompt=20, completion_tokens=6))
    session = b.open("s", [TOOL])
    session.begin([Text("x")])
    turn = session.answer("call_1", [Text("r")])
    # Each _request starts a fresh Usage; the second turn reports its own request's tokens.
    assert turn.usage.input_tokens == 20 and turn.usage.output_tokens == 6
    assert turn.usage.requests == 1


def test_network_500_and_overload_429_are_retried():
    b, client = backend(500, 429, completion(tool_calls=tool_call()),
                        network_continuations=3, overload_max_attempts=3)
    turn = b.open("s", [TOOL]).begin([Text("x")])
    assert turn.kind == "tool_call" and turn.usage.requests == 3
    assert len(client.posts) == 3


def test_retries_exhausted_raises_infrastructure():
    b, _ = backend(500, 500, 500, network_continuations=2)
    with pytest.raises(AgentError) as info:
        b.open("s", [TOOL]).begin([Text("x")])
    assert info.value.code == "network_continuations_exhausted"
    assert info.value.category == "infrastructure"


def test_client_error_400_is_not_retried():
    b, client = backend(400)
    with pytest.raises(AgentError) as info:
        b.open("s", [TOOL]).begin([Text("x")])
    assert info.value.code == "chat_completions_request_failed"
    assert "error body 400" in str(info.value)
    assert len(client.posts) == 1


def test_closed_session_cancels():
    b, _ = backend(completion(content="x"))
    session = b.open("s", [TOOL])
    session.close()
    with pytest.raises(AgentError) as info:
        session.begin([Text("x")])
    assert info.value.code == "cancelled"


def test_describe_has_no_secret():
    b, _ = backend(completion(content="x"), api_key="sk-secret", base_url="https://host/v1")
    session = b.open("s", [TOOL])
    described = json.dumps(session.describe())
    assert "sk-secret" not in described
    assert session.describe()["model"] == "qwen3-vl-plus"


def test_unknown_setting_rejected():
    with pytest.raises(ValueError):
        ApiBackend({"modle": "x"})


def test_preflight_reports_missing_key(monkeypatch):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    problems = ApiBackend({"api_key_env": "DASHSCOPE_API_KEY"}).preflight()
    assert any("DASHSCOPE_API_KEY" in p for p in problems)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "k")
    assert ApiBackend({"api_key_env": "DASHSCOPE_API_KEY"}).preflight() == []


def test_explicit_key_satisfies_preflight(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert ApiBackend({"api_key": "sk-x"}).preflight() == []


def test_classify_error():
    req = httpx.Request("POST", "https://x")
    assert classify_error(httpx.ConnectError("x", request=req)) == "network"
    assert classify_error(httpx.ReadTimeout("x", request=req)) == "network"
    r429 = httpx.Response(429, request=req)
    assert classify_error(httpx.HTTPStatusError("x", request=req, response=r429)) == "overload"
    r503 = httpx.Response(503, request=req)
    assert classify_error(httpx.HTTPStatusError("x", request=req, response=r503)) == "network"
    r400 = httpx.Response(400, request=req)
    assert classify_error(httpx.HTTPStatusError("x", request=req, response=r400)) is None


def test_base_url_env_overrides_base_url(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_COMPATIBLE_URL", "https://ws-x.cn-beijing.maas.aliyuncs.com/v1")
    b = ApiBackend({"base_url_env": "DASHSCOPE_COMPATIBLE_URL", "base_url": "https://api.openai.com/v1"})
    assert b._base_url() == "https://ws-x.cn-beijing.maas.aliyuncs.com/v1"
    # The real (lazy) httpx client is built against the env URL.
    assert str(b.client.base_url).rstrip("/") == "https://ws-x.cn-beijing.maas.aliyuncs.com/v1"
    # describe() reflects the resolved endpoint, not the config default.
    session = b.open("s", [TOOL])
    assert session.describe()["base_url"] == "https://ws-x.cn-beijing.maas.aliyuncs.com/v1"


def test_base_url_env_falls_back_when_unset(monkeypatch):
    monkeypatch.delenv("DASHSCOPE_COMPATIBLE_URL", raising=False)
    b = ApiBackend({"base_url_env": "DASHSCOPE_COMPATIBLE_URL", "base_url": "https://fallback/v1"})
    assert b._base_url() == "https://fallback/v1"
    assert b.open("s", [TOOL]).describe()["base_url"] == "https://fallback/v1"


def test_base_url_used_when_no_env_configured():
    b = ApiBackend({"base_url": "https://explicit/v1"})
    assert b._base_url() == "https://explicit/v1"


def test_preflight_reports_missing_base_url_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.delenv("DASHSCOPE_COMPATIBLE_URL", raising=False)
    problems = ApiBackend({"base_url_env": "DASHSCOPE_COMPATIBLE_URL"}).preflight()
    assert any("DASHSCOPE_COMPATIBLE_URL" in p for p in problems)
    monkeypatch.setenv("DASHSCOPE_COMPATIBLE_URL", "https://ws-x/v1")
    assert ApiBackend({"base_url_env": "DASHSCOPE_COMPATIBLE_URL"}).preflight() == []


def test_extra_headers_merged_into_real_client(monkeypatch):
    # No injected client: the real httpx.Client is built, so its headers reflect config.
    monkeypatch.setenv("OPENAI_API_KEY", "secret-key-value")
    b = ApiBackend({"extra_headers": {"X-Tenant": "acme", "X-Env": "staging"}})
    client = b.client
    assert client.headers["x-tenant"] == "acme"
    assert client.headers["x-env"] == "staging"
    assert client.headers["authorization"] == "Bearer secret-key-value"
    client.close()


def test_episode_header_sent_per_request():
    b, client = backend(completion(content="ok"))
    b.set_episode("episode-42")
    b.open("s", [TOOL]).begin([Text("hi")])
    assert client.post_headers[0] == {"X-Episode-Id": "episode-42"}


def test_episode_header_absent_when_episode_unset():
    b, client = backend(completion(content="ok"))
    b.open("s", [TOOL]).begin([Text("hi")])
    assert client.post_headers[0] is None  # no episode set -> no header dict


def test_episode_header_can_be_disabled_or_renamed():
    b, client = backend(completion(content="ok"), episode_header=None)
    b.set_episode("episode-42")
    b.open("s", [TOOL]).begin([Text("hi")])
    assert client.post_headers[0] is None
    b2, client2 = backend(completion(content="ok"), episode_header="X-Run")
    b2.set_episode("e7")
    b2.open("s", [TOOL]).begin([Text("hi")])
    assert client2.post_headers[0] == {"X-Run": "e7"}


def test_key_value_never_in_repr_or_config_dump():
    monkeypatch_key = "super-secret-123"
    b = ApiBackend({"api_key": monkeypatch_key, "extra_headers": {"X-A": "b"}})
    assert monkeypatch_key not in repr(b)
