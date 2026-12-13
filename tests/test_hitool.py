"""hiTool host tools over real MCP streamable HTTP, against a local stand-in gateway.

The stand-in offers ``echo`` (hiTool's own schema) and ``detect`` (hiTool's announced interface,
returning text plus an image), so these tests need ``mcp`` and ``uvicorn`` but not hiTool. A run
against a real gateway is opt-in: set ``HIAGENT_HITOOL_URL``.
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

from hiagent.agents import build_agent
from hiagent.backends.model.base import Image, Text, ToolDef
from hiagent.backends.model.echo import EchoBackend
from hiagent.run import CodeTask, run
from hiagent.tools.base import HostTool
from hiagent.tools.hitool import connect, resolve_image
from hiagent.types import ActionSpec, EpisodeContext, Observation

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
    server = MCPServer("hitool-standin")
    seen = {}

    @server.tool(description="Echo text back.")
    def echo(text: str) -> str:
        return f"echo: ok\ntext: {text}"

    @server.tool(description="Detect objects named by labels in an image.")
    def detect(image: str, labels: list[str]) -> list:
        seen["image"] = image
        if not image.startswith("data:image/png;base64,"):
            raise ValueError("expected a data URI")
        return [f"detect: ok, {len(labels)} labels, 1 detection",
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
    client, tools = connect(gateway["url"], allow=["detect"])
    try:
        assert [t.definition.name for t in tools] == ["detect"]
        assert tools[0].image_params == ["image"]
        assert "camera:<name>" in tools[0].definition.description
    finally:
        client.close()
    with pytest.raises(ValueError, match="does not offer"):
        connect(gateway["url"], allow=["segment"])


def test_call_resolves_image_reference_and_returns_image(gateway):
    client, tools = connect(gateway["url"])
    try:
        by_name = {t.definition.name: t for t in tools}
        obs = Observation(instruction="x", images={"top": PNG})
        parts, failed = by_name["detect"].call({"image": "camera:top", "labels": ["cup"]}, obs)
        assert not failed
        assert isinstance(parts[0], Text) and "1 detection" in parts[0].text
        assert isinstance(parts[1], Image) and parts[1].data == PNG
        assert gateway["seen"]["image"].startswith("data:image/png;base64,")
        parts, failed = by_name["detect"].call({"image": "camera:side", "labels": []}, obs)
        assert failed and "no observation image" in parts[0].text
        parts, failed = by_name["echo"].call({"text": "hi"}, obs)
        assert not failed and "text: hi" in parts[0].text
    finally:
        client.close()


class _ObserveTool(HostTool):
    """A stub robot observation tool that returns one camera image, like hiRobot's."""

    def __init__(self, image: bytes) -> None:
        self.definition = ToolDef(name="get_observation", description="Look at the scene.",
                                  input_schema={"type": "object", "properties": {}})
        self._image = image

    def call(self, arguments, observation):
        return [Text("scene"), Image(self._image, "image/png")], False


def test_tool_calls_method_drives_hitool_over_mcp(gateway):
    """The ``tool_calls`` agent reaches a real hiTool ``detect`` over MCP mid-episode.

    This replaces the old demo-based coverage: a get_observation image flows into a later
    ``detect`` call as a ``camera:``/``image:`` reference, resolved and sent over MCP to the gateway.
    """
    client, mcp_tools = connect(gateway["url"], allow=["detect"])
    try:
        steps = iter([
            ("get_observation", {}),
            ("detect", {"image": "image:0", "labels": ["dot"]}),
            ("finish", {"summary": "found it", "outcome": "success"}),
        ])

        def responder(session):
            name, args = next(steps)
            return session.new_call(name, args)

        agent = build_agent("tool_calls", EchoBackend({"responder": responder}))
        spec = ActionSpec(size=2, low=(-1.0, -1.0), high=(1.0, 1.0), names=("dx", "dy"),
                          description="move")
        ctx = EpisodeContext(action_spec=spec, cameras=("top",))
        task = CodeTask(context=ctx, bridge=None, episode_id="ep1")
        result = run(task, agent=agent, backend="echo",
                     tools=[_ObserveTool(_rgb_png(64, 64)), *mcp_tools])
        assert result.stop_reason == "finished"
        assert result.answer == "found it"
        assert gateway["seen"]["image"].startswith("data:image/png;base64,")
    finally:
        client.close()


def test_resolve_image():
    obs = Observation(instruction="x", images={"a": PNG, "b": b"\xff\xd8\xff..."})
    assert resolve_image("image:1", obs).startswith("data:image/jpeg;base64,")
    assert resolve_image("/abs/path.png", obs) == "/abs/path.png"
    with pytest.raises(ValueError):
        resolve_image("image:5", obs)


@pytest.mark.skipif(not os.environ.get("HIAGENT_HITOOL_URL"), reason="no real hiTool gateway")
def test_real_gateway():
    """Calls whichever of ``echo`` and ``detect`` the gateway offers."""
    client, tools = connect(os.environ["HIAGENT_HITOOL_URL"])
    try:
        by_name = {t.definition.name: t for t in tools}
        assert by_name.keys() & {"echo", "detect"}, sorted(by_name)
        obs = Observation(instruction="x", images={"top": PNG})
        if "echo" in by_name:
            parts, failed = by_name["echo"].call({"text": "hi"}, obs)
            assert not failed and "hi" in parts[0].text
        if "detect" in by_name:
            # Grounding DINO's preprocessor cannot read a 1x1 image; use a real-sized one.
            obs = Observation(instruction="x", images={"top": _rgb_png(64, 64)})
            assert by_name["detect"].image_params == ["image"]
            parts, failed = by_name["detect"].call({"image": "camera:top", "labels": ["dot"]}, obs)
            assert not failed and parts[0].text.startswith("detect: ok")
            assert any(isinstance(p, Image) for p in parts)  # the annotated image
            parts, failed = by_name["detect"].call({"image": "camera:top", "labels": []}, obs)
            assert failed and "INVALID_INPUT" in parts[0].text
    finally:
        client.close()
