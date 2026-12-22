"""Extra HTTP headers on an MCP connection: a bearer token reaches a server that requires one.

The server is a local stand-in: an MCP app behind a small ASGI check that answers 401 unless the
request carries ``Authorization: Bearer secret``, the way a login-protected server behaves.
"""
from __future__ import annotations

import socket
import threading
import time

import pytest

pytest.importorskip("mcp")
uvicorn = pytest.importorskip("uvicorn")

from hiagent.tools.mcp import StdioServer, bearer_headers, connect_mcp

TOKEN = "secret-token-123"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def guarded():
    from mcp.server.mcpserver import MCPServer

    server = MCPServer("guarded")

    @server.tool(description="Say hi.")
    def hello() -> str:
        return "hi"

    inner = server.streamable_http_app(host="127.0.0.1")
    seen: list = []

    async def app(scope, receive, send):
        if scope["type"] == "http":
            auth = dict(scope["headers"]).get(b"authorization", b"").decode()
            seen.append(auth)
            if auth != f"Bearer {TOKEN}":
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"text/plain")]})
                await send({"type": "http.response.body", "body": b"unauthorized"})
                return
        await inner(scope, receive, send)

    port = _free_port()
    uv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=uv.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not uv.started and time.monotonic() < deadline:
        time.sleep(0.05)
    yield {"url": f"http://127.0.0.1:{port}/mcp", "seen": seen}
    uv.should_exit = True
    thread.join(5)


def test_headers_reach_the_server(guarded):
    client, tools = connect_mcp(guarded["url"], headers={"Authorization": f"Bearer {TOKEN}"})
    try:
        parts, failed = tools[0].call({}, None)
        assert not failed and parts[0].text == "hi"
    finally:
        client.close()
    assert guarded["seen"] and all(a == f"Bearer {TOKEN}" for a in guarded["seen"])


def test_missing_token_fails_and_the_error_has_no_token(guarded):
    with pytest.raises(ConnectionError, match="HTTP 401.*no token was sent") as info:
        connect_mcp(guarded["url"])
    assert TOKEN not in repr(info.value)
    with pytest.raises(ConnectionError, match="HTTP 401.*refused") as info:
        connect_mcp(guarded["url"], headers={"Authorization": "Bearer wrong-token"})
    assert "wrong-token" not in repr(info.value) and "wrong-token" not in str(info.value)


def test_headers_rejected_for_stdio():
    with pytest.raises(ValueError, match="HTTP"):
        connect_mcp(StdioServer("true"), headers={"Authorization": "Bearer x"})


def test_bearer_headers_from_env(monkeypatch):
    monkeypatch.delenv("HIAGENT_MCP_TOKEN", raising=False)
    assert bearer_headers() is None
    monkeypatch.setenv("HIAGENT_MCP_TOKEN", "  abc  ")
    assert bearer_headers() == {"Authorization": "Bearer abc"}
    monkeypatch.setenv("OTHER_TOKEN", "z")
    assert bearer_headers("OTHER_TOKEN") == {"Authorization": "Bearer z"}


def test_cli_run_sends_env_token_to_url_server(capsys, monkeypatch):
    from hiagent import serve
    from hiagent.cli import main
    from hiagent.run import RunResult
    from hiagent.types import Usage

    got = {}

    def fake_drive(server, instruction, *, config, limits=None, handle=None, headers=None):
        got["server"], got["headers"] = server, headers
        return RunResult(answer="done", stop_reason="finished", usage=Usage(), steps=0,
                         latency_s=0.0)

    monkeypatch.setattr(serve, "drive_agent_over_mcp", fake_drive)
    monkeypatch.setenv("HIAGENT_MCP_TOKEN", TOKEN)
    rc = main(["run", "--agent", "tool_calls", "--task", "look", "--backend", "echo",
               "--mcp", "http://127.0.0.1:1/mcp"])
    assert rc == 0, capsys.readouterr().err
    assert got["headers"] == {"Authorization": f"Bearer {TOKEN}"}
    assert TOKEN not in capsys.readouterr().out
