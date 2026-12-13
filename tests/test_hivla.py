"""hiVLA host tools over real MCP streamable HTTP, against a local stand-in gateway.

The stand-in offers ``describe`` (a plain text tool) and ``predict_actions`` (hiVLA's announced
interface: it takes an observation image and returns text plus the frame it reasoned over), so these
tests need ``mcp`` and ``uvicorn`` but not hiVLA. A run against a real gateway is opt-in: set
``HIAGENT_HIVLA_URL``.
"""
from __future__ import annotations

import base64
import os
import socket
import struct
import threading
import time
import zlib

import pytest

pytest.importorskip("mcp")
uvicorn = pytest.importorskip("uvicorn")

from hiagent.backends.model.base import Image, Text
from hiagent.tools.hivla import connect, resolve_image
from hiagent.types import Observation

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8Dw"
                       "HwAFBQIAX8jx0gAAAABJRU5ErkJggg==")


def _rgb_png(width: int, height: int) -> bytes:
    """A grey RGB PNG with a dark square in the middle, built with the standard library."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    rows = b""
    for y in range(height):
        row = bytearray(b"\x00")  # filter type: none
        for x in range(width):
            inside = width // 4 <= x < 3 * width // 4 and height // 4 <= y < 3 * height // 4
            row += bytes((40, 40, 40) if inside else (220, 220, 220))
        rows += bytes(row)
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows))
            + chunk(b"IEND", b""))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def gateway():
    from mcp.server.mcpserver import Image as McpImage
    from mcp.server.mcpserver import MCPServer

    port = _free_port()
    server = MCPServer("hivla-standin")
    seen = {}

    @server.tool(description="Describe the VLA.")
    def describe() -> str:
        return "vla: ready"

    @server.tool(description="Propose an action chunk for an observation image.")
    def predict_actions(image: str) -> list:
        seen["image"] = image
        if not image.startswith("data:image/png;base64,"):
            raise ValueError("expected a data URI")
        return ['predict_actions: ok, 1 chunk of 8 steps',
                McpImage(data=base64.b64decode(image.split(",", 1)[1]), format="png")]

    app = server.streamable_http_app(host="127.0.0.1")
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    uv = uvicorn.Server(config)
    thread = threading.Thread(target=uv.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not uv.started and time.monotonic() < deadline:
        time.sleep(0.05)
    yield {"url": f"http://127.0.0.1:{port}/mcp", "seen": seen}
    uv.should_exit = True
    thread.join(5)


def test_connect_lists_and_filters(gateway):
    client, tools = connect(gateway["url"], allow=["predict_actions"])
    try:
        assert [t.definition.name for t in tools] == ["predict_actions"]
        assert tools[0].image_params == ["image"]
        assert "camera:<name>" in tools[0].definition.description
    finally:
        client.close()
    with pytest.raises(ValueError, match="does not offer"):
        connect(gateway["url"], allow=["vla"])


def test_predict_resolves_image_reference_and_returns_image(gateway):
    client, tools = connect(gateway["url"])
    try:
        by_name = {t.definition.name: t for t in tools}
        obs = Observation(instruction="x", images={"top": PNG})
        parts, failed = by_name["predict_actions"].call({"image": "camera:top"}, obs)
        assert not failed
        assert isinstance(parts[0], Text) and "1 chunk" in parts[0].text
        assert isinstance(parts[1], Image) and parts[1].data == PNG
        assert gateway["seen"]["image"].startswith("data:image/png;base64,")
        parts, failed = by_name["predict_actions"].call({"image": "camera:side"}, obs)
        assert failed and "no observation image" in parts[0].text
        parts, failed = by_name["describe"].call({}, obs)
        assert not failed and "vla: ready" in parts[0].text
    finally:
        client.close()


def test_resolve_image():
    obs = Observation(instruction="x", images={"a": PNG, "b": b"\xff\xd8\xff..."})
    assert resolve_image("image:1", obs).startswith("data:image/jpeg;base64,")
    assert resolve_image("/abs/path.png", obs) == "/abs/path.png"
    with pytest.raises(ValueError):
        resolve_image("image:5", obs)


@pytest.mark.skipif(not os.environ.get("HIAGENT_HIVLA_URL"), reason="no real hiVLA gateway")
def test_real_gateway():
    """Calls ``predict_actions`` on a real hiVLA gateway if one is offered."""
    client, tools = connect(os.environ["HIAGENT_HIVLA_URL"])
    try:
        by_name = {t.definition.name: t for t in tools}
        assert "predict_actions" in by_name, sorted(by_name)
        obs = Observation(instruction="x", images={"top": _rgb_png(64, 64)})
        assert by_name["predict_actions"].image_params == ["image"]
        parts, failed = by_name["predict_actions"].call({"image": "camera:top"}, obs)
        assert not failed and isinstance(parts[0], Text)
    finally:
        client.close()
