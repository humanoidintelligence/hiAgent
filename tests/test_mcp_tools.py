"""Unit tests for the generic MCP connector (:mod:`hiagent.tools.mcp`).

These use a fake client and fake MCP result objects, so they run without the ``mcp`` package or a
live server. They check the parts an agent relies on: image-reference resolution, argument
validation, result conversion, and the allow-list in :func:`connect_mcp`.
"""
from __future__ import annotations

import base64
import json

import pytest

from hiagent.backends.model.base import Image, Text
from hiagent.tools.mcp import (
    McpTool,
    connect_mcp,
    image_params,
    resolve_image,
    result_parts,
)
from hiagent.types import Observation

PNG = b"\x89PNG\r\n\x1a\n"
JPEG = b"\xff\xd8\xff\x00"


class _FakeBlock:
    def __init__(self, type_, **kw):
        self.type = type_
        for k, v in kw.items():
            setattr(self, k, v)


class _FakeResult:
    def __init__(self, content, structured_content=None, is_error=False):
        self.content = content
        self.structured_content = structured_content
        self.is_error = is_error


class _FakeClient:
    """Records calls and returns a queued result."""

    def __init__(self, result):
        self._result = result
        self.calls: list[tuple[str, dict]] = []

    def call(self, name, arguments):
        self.calls.append((name, dict(arguments)))
        return self._result


def test_image_params_detection():
    schema = {"properties": {"image": {}, "left_image": {}, "thumb": {"format": "image"},
                             "text": {"type": "string"}}}
    assert set(image_params(schema)) == {"image", "left_image", "thumb"}


def test_resolve_image_by_name_and_index():
    obs = Observation(instruction="x", images={"front": PNG, "wrist": JPEG})
    assert resolve_image("camera:front", obs).startswith("data:image/png;base64,")
    assert resolve_image("image:1", obs).startswith("data:image/jpeg;base64,")
    assert resolve_image("not-a-ref", obs) == "not-a-ref"
    with pytest.raises(ValueError):
        resolve_image("camera:missing", obs)


def test_result_parts_text_image_and_structured():
    img64 = base64.b64encode(PNG).decode()
    result = _FakeResult(
        content=[_FakeBlock("text", text="hello"),
                 _FakeBlock("image", data=img64, mimeType="image/png")],
        structured_content={"k": 1})
    parts, failed = result_parts(result)
    assert not failed
    assert any(isinstance(p, Text) and p.text == "hello" for p in parts)
    assert any(isinstance(p, Image) and p.data == PNG for p in parts)
    # structuredContent must reach the model even when a summary text block is present
    assert any(isinstance(p, Text) and p.text == json.dumps({"k": 1}) for p in parts)


def test_result_parts_structured_not_duplicated_when_already_text():
    dumped = json.dumps({"k": 1})
    result = _FakeResult(content=[_FakeBlock("text", text=dumped)],
                         structured_content={"k": 1})
    parts, _ = result_parts(result)
    assert sum(isinstance(p, Text) and p.text == dumped for p in parts) == 1


def test_result_parts_empty_and_error():
    parts, failed = result_parts(_FakeResult(content=[], is_error=True))
    assert failed and isinstance(parts[0], Text) and "empty" in parts[0].text


def test_mcp_tool_resolves_image_arg_then_calls():
    client = _FakeClient(_FakeResult(content=[_FakeBlock("text", text="ok")]))
    tool = McpTool(client, "detect", "Find objects.",
                   {"properties": {"image": {"format": "image"}, "label": {"type": "string"}}})
    assert tool.definition.description.endswith("observation.")  # IMAGE_HINT appended
    obs = Observation(instruction="x", images={"front": PNG})
    _parts, failed = tool.call({"image": "camera:front", "label": "cup"}, obs)
    assert not failed
    name, args = client.calls[0]
    assert name == "detect" and args["label"] == "cup"
    assert args["image"].startswith("data:image/png;base64,")


def test_mcp_tool_rejects_bad_arguments():
    tool = McpTool(_FakeClient(_FakeResult(content=[])), "t", "d", {"properties": {}})
    obs = Observation(instruction="x")
    parts, failed = tool.call("not json", obs)
    assert failed and "not valid JSON" in parts[0].text


class _Offered:
    def __init__(self, name):
        self.name = name
        self.description = f"{name} tool"
        self.input_schema = {"properties": {}}


def test_connect_mcp_allow_list(monkeypatch):
    import hiagent.tools.mcp as mcp_mod

    created = {}

    class _StubClient:
        def __init__(self, url, timeout_s=300.0):
            created["url"] = url
        def list_tools(self):
            return [_Offered("describe_robot"), _Offered("send_actions"), _Offered("secret")]
        def close(self):
            created["closed"] = True

    monkeypatch.setattr(mcp_mod, "McpClient", _StubClient)
    _client, tools = connect_mcp("http://robot", allow=["describe_robot", "send_actions"])
    assert {t.definition.name for t in tools} == {"describe_robot", "send_actions"}

    with pytest.raises(ValueError, match="does not offer"):
        connect_mcp("http://robot", allow=["nope"])
    assert created.get("closed") is True
