"""A generic MCP server as host tools for an agent.

hiAgent reaches robot bodies and perception over MCP (DESIGN.md section 2). This module is the
transport-neutral core: :func:`connect_mcp` opens one client to any MCP server, lists its tools
and wraps the allowed ones as :class:`~hiagent.tools.base.HostTool`. hiTool (``tools/hitool.py``)
and the native robot agent both build on it; nothing here is hiTool- or robot-specific.

Two transports: a URL is reached over streamable HTTP; a :class:`StdioServer` is started as a
subprocess and spoken to over its stdin/stdout (the server lives as long as the client and is
stopped by :meth:`McpClient.close`). Servers that only offer stdio, such as desktop-control agents,
use the second.

A JSON-RPC error the server answers a tool call with (a refused or blocked action) comes back to
the model as a failed tool result, like an ``isError`` result, instead of ending the run. A lost
connection (the server process exited, the HTTP session dropped) raises ``ConnectionError``.

Image arguments: an MCP ``image`` parameter takes a path, raw base64 or a data URI. The model
cannot copy image bytes, so it refers to an image of the current observation by camera name
(``"camera:<name>"``) or by index (``"image:<index>"``); :class:`McpTool` replaces that reference
with the image's data URI before calling. The observation is supplied per call, so a tool can
resolve against whatever the latest ``get_observation`` returned (see
:class:`hiagent.agents.tool_calls.LatestObservation`). Requires ``pip install 'hiagent[mcp]'``.
"""
from __future__ import annotations

import asyncio
import base64
import json
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Union

from hiagent.backends.model.base import Image, Part, Text, ToolDef
from hiagent.tools.base import HostTool
from hiagent.types import Observation

IMAGE_HINT = (' Pass "camera:<name>" or "image:<index>" to use an image of the current '
              'observation.')


def image_params(schema: Mapping[str, Any]) -> list[str]:
    """Names of parameters that take an image: named ``image``/``*_image`` or ``format: image``."""
    names = []
    for name, prop in (schema.get("properties") or {}).items():
        if not isinstance(prop, dict):
            continue
        if name == "image" or name.endswith("_image") or prop.get("format") == "image":
            names.append(name)
    return names


def resolve_image(value: Any, observation: Observation) -> Any:
    """Replace ``camera:<name>`` / ``image:<index>`` with the image's data URI."""
    if not isinstance(value, str):
        return value
    names = list(observation.images)
    data: bytes | None = None
    if value.startswith("camera:"):
        data = observation.images.get(value[len("camera:"):])
    elif value.startswith("image:") and value[len("image:"):].isdigit():
        index = int(value[len("image:"):])
        data = observation.images[names[index]] if index < len(names) else None
    else:
        return value
    if data is None:
        raise ValueError(f"no observation image {value!r}; cameras: {names}")
    media = "image/jpeg" if data[:3] == b"\xff\xd8\xff" else "image/png"
    return f"data:{media};base64," + base64.b64encode(data).decode()


class _Loop:
    """A background event loop holding one MCP client session open."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def run(self, coro: Any, timeout: float | None) -> Any:
        future: Future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return future.result(timeout)

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)


@dataclass(frozen=True)
class StdioServer:
    """An MCP server started as a subprocess and reached over its stdin/stdout.

    Args:
        command: The executable to start (looked up on ``PATH`` if not a path).
        args: Its arguments, e.g. ``("mcp", "--headless")``.
        env: Extra environment variables. The subprocess otherwise gets only the MCP SDK's small
            default environment (``HOME``, ``PATH``, ``USER`` and the like) plus this process's
            display variables (:data:`DISPLAY_ENV`), so a desktop server reaches the same screen.
            A key given here wins over the inherited one.
        cwd: Working directory for the subprocess.
    """

    command: str
    args: Sequence[str] = ()
    env: Mapping[str, str] | None = None
    cwd: str | None = None

    def __str__(self) -> str:
        return "stdio:" + " ".join([self.command, *self.args])


#: Display variables a stdio subprocess inherits from this process when set (X11, Wayland).
DISPLAY_ENV = ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "XDG_RUNTIME_DIR")


def _stdio_env(extra: Mapping[str, str] | None) -> dict[str, str] | None:
    """Inherited display variables with ``extra`` on top; ``None`` when there is nothing to add."""
    import os

    env = {k: os.environ[k] for k in DISPLAY_ENV if os.environ.get(k)}
    env.update(extra or {})
    return env or None


#: Where an MCP server is: a streamable-HTTP URL, or a subprocess to start.
McpServer = Union[str, StdioServer]


def _transport_lost(exc: Any) -> bool:
    """Whether an ``MCPError`` means the connection is gone rather than the server refusing a call.

    The SDK reports a closed connection as ``CONNECTION_CLOSED`` with the message ``"Connection
    closed"`` (stdio process exited, session closed) or ``"SSE stream ..."`` (HTTP stream dropped),
    and a 404 on a live HTTP session as ``INVALID_REQUEST "Session terminated"``. Those are
    infrastructure failures the run must not hide from its caller.

    The code alone is not enough: ``CONNECTION_CLOSED`` is -32000, the first code of JSON-RPC's
    server-error range, which servers also use for ordinary refusals (DeskDive answers an unknown
    monitor with ``-32000 "Invalid input: monitor primary"``). Such a refusal goes to the model as a
    failed tool result. A connection that is really gone is also caught by the caller's
    ``client.alive`` check, whatever the message.
    """
    from mcp.types import CONNECTION_CLOSED, INVALID_REQUEST

    code = getattr(exc, "code", None)
    message = getattr(exc, "message", "") or ""
    if code == CONNECTION_CLOSED:
        return message == "Connection closed" or message.startswith("SSE stream ")
    return code == INVALID_REQUEST and message == "Session terminated"


def _first_leaf(exc: BaseException) -> BaseException:
    """The first non-group exception inside an exception group (py311+), else ``exc`` itself."""
    while getattr(exc, "exceptions", None):
        exc = exc.exceptions[0]  # type: ignore[attr-defined]
    return exc


class McpClient:
    """One MCP connection to a server, over streamable HTTP or stdio.

    The transport and session are entered and exited by one long-lived task on a background event
    loop, so closing runs in the task that opened them (the SDK's task groups require it). For a
    :class:`StdioServer`, :meth:`close` also stops the subprocess: the SDK closes its stdin, then
    terminates and finally kills it if it does not exit.

    Args:
        server: A URL (streamable HTTP) or a :class:`StdioServer`.
        timeout_s: Per-call timeout.
        headers: Extra HTTP headers sent with every request to a URL server, e.g.
            ``{"Authorization": "Bearer ..."}``. Kept private: never logged, printed or put in an
            error message. Not allowed with a :class:`StdioServer`.
    """

    def __init__(self, server: McpServer, timeout_s: float = 300.0,
                 headers: Mapping[str, str] | None = None) -> None:
        if headers and not isinstance(server, str):
            raise ValueError("headers only apply to an HTTP MCP server, not a stdio one")
        self.server = server
        self.url = server if isinstance(server, str) else None
        self.timeout_s = timeout_s
        self._headers = dict(headers) if headers else None
        self._loop = _Loop()
        self._session: Any = None
        self._task: Any = None
        self._closing: Any = None
        self._closed = False
        self._opened: Any = None
        self._refused: int | None = None  # 401/403 seen from a URL server (the SDK drops it)
        try:
            self._loop.run(self._start(), timeout=30)
        except BaseException as exc:
            self._shutdown_quietly()
            if isinstance(exc, (KeyboardInterrupt, SystemExit, OSError)):
                raise
            # The SDK reports a server that never answered as an exception group (or a bare
            # MCPError); give callers one ConnectionError, as for an unreachable URL.
            leaf = _first_leaf(exc)
            if self._refused is not None:
                hint = ("a token was sent but was refused (wrong or revoked?)" if headers
                        else f"no token was sent; set ${TOKEN_ENV}")
                raise ConnectionError(f"MCP server {server} refused the connection "
                                      f"(HTTP {self._refused}, likely an auth failure: "
                                      f"{hint})") from exc
            raise ConnectionError(f"MCP server {server} did not start: "
                                  f"{type(leaf).__name__}: {leaf}") from exc

    async def _start(self) -> None:
        opened = asyncio.get_running_loop().create_future()
        self._opened = opened
        self._closing = asyncio.Event()
        self._task = asyncio.ensure_future(self._hold(opened))
        await asyncio.shield(opened)

    async def _hold(self, opened: Any) -> None:
        """Open the transport and session, wait for :meth:`close`, then exit them in this task."""
        from contextlib import AsyncExitStack

        from mcp import ClientSession

        try:
            async with AsyncExitStack() as stack:
                read, write = await self._transport(stack)
                self._session = await stack.enter_async_context(ClientSession(read, write))
                await self._session.initialize()
                opened.set_result(None)
                await self._closing.wait()
        except BaseException as exc:
            if not opened.done():
                opened.set_exception(exc)
                return
            raise

    async def _transport(self, stack: Any) -> tuple[Any, Any]:
        if isinstance(self.server, StdioServer):
            from mcp.client.stdio import StdioServerParameters, stdio_client

            params = StdioServerParameters(command=self.server.command,
                                           args=list(self.server.args),
                                           env=_stdio_env(self.server.env),
                                           cwd=self.server.cwd)
            streams = await stack.enter_async_context(stdio_client(params))
        else:
            from mcp.client.streamable_http import streamable_http_client
            from mcp.shared._httpx_utils import create_mcp_http_client

            async def note_refusal(response: Any) -> None:
                if response.status_code in (401, 403) and self._refused is None:
                    self._refused = response.status_code

            http_client = await stack.enter_async_context(
                create_mcp_http_client(headers=self._headers))
            http_client.event_hooks["response"].append(note_refusal)
            streams = await stack.enter_async_context(
                streamable_http_client(self.server, http_client=http_client))
        return streams[0], streams[1]

    def list_tools(self) -> list[Any]:
        result = self._loop.run(self._session.list_tools(), timeout=30)
        return list(result.tools)

    def call(self, name: str, arguments: Mapping[str, Any]) -> Any:
        return self._loop.run(self._session.call_tool(name, dict(arguments)),
                              timeout=self.timeout_s)

    @property
    def alive(self) -> bool:
        """Whether the connection is still open (the task holding it has not ended)."""
        return not self._closed and self._task is not None and not self._task.done()

    async def _stop(self) -> None:
        """Ask the holder task to exit; cancel it if it does not finish in time (e.g. stuck opening)."""
        task = self._task
        if task is None:
            return
        self._task = None
        if self._closing is not None:
            self._closing.set()
        if self._opened is None or not self._opened.done():
            # Still opening (e.g. stuck in the handshake): nothing will see the closing event.
            task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=10)
        except BaseException:  # noqa: BLE001 - timed out or failed while closing: force it
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=10)
            except BaseException:  # noqa: BLE001, S110 - closing a dead connection
                pass

    def _shutdown_quietly(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._loop.run(self._stop(), timeout=25)
        except Exception:  # noqa: BLE001, S110 - closing a dead connection
            pass
        self._loop.stop()

    def close(self) -> None:
        self._shutdown_quietly()


def _attr(obj: Any, *names: str) -> Any:
    """First present attribute; mcp 2 uses snake_case (``input_schema``), mcp 1 camelCase."""
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return None


def result_parts(result: Any) -> tuple[list[Part], bool]:
    """MCP ``CallToolResult`` to content parts and an error flag.

    ``structuredContent``, when present, is always surfaced as a JSON text part. Every hi* server
    (hiRobot, hiTool) puts a short human summary in the text block and the full ``{ok, code,
    message, data, frames}`` envelope in ``structuredContent`` — the arrays the model needs (masks,
    boxes, grasp poses) live only there, so dropping it whenever a summary was present left the model
    with the summary alone. It is appended after the server's own content; a server that already
    mirrors the same JSON into a text block (the MCP backward-compat pattern) is not duplicated.
    """
    parts: list[Part] = []
    for block in getattr(result, "content", None) or []:
        kind = getattr(block, "type", None)
        if kind == "text":
            parts.append(Text(block.text))
        elif kind == "image":
            media = _attr(block, "mime_type", "mimeType") or "image/png"
            parts.append(Image(base64.b64decode(block.data), media))
    structured = _attr(result, "structured_content", "structuredContent")
    if structured:
        dumped = json.dumps(structured)
        if not any(isinstance(p, Text) and p.text == dumped for p in parts):
            parts.append(Text(dumped))
    if not parts:
        parts.append(Text("(empty result)"))
    return parts, bool(_attr(result, "is_error", "isError"))


class McpTool(HostTool):
    """One MCP tool, called through a shared :class:`McpClient`.

    Image-typed parameters (see :func:`image_params`) accept a ``camera:``/``image:`` reference to
    the observation passed into :meth:`call`, resolved to a data URI before the call. When the tool
    has such a parameter its description gets :data:`IMAGE_HINT` appended so the model knows.
    """

    def __init__(self, client: McpClient, name: str, description: str,
                 input_schema: Mapping[str, Any]) -> None:
        self.client = client
        self.image_params = image_params(input_schema)
        if self.image_params:
            description = description.rstrip() + IMAGE_HINT
        self.definition = ToolDef(name=name, description=description,
                                  input_schema=dict(input_schema))

    def call(self, arguments: Any, observation: Observation) -> tuple[list[Part], bool]:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                return [Text(f"{self.definition.name}: arguments are not valid JSON")], True
        if not isinstance(arguments, dict):
            return [Text(f"{self.definition.name}: arguments must be an object")], True
        try:
            resolved = {k: resolve_image(v, observation) if k in self.image_params else v
                        for k, v in arguments.items()}
        except ValueError as exc:
            return [Text(f"{self.definition.name}: {exc}")], True
        from mcp.shared.exceptions import MCPError

        try:
            result = self.client.call(self.definition.name, resolved)
        except MCPError as exc:
            if _transport_lost(exc) or not getattr(self.client, "alive", True):
                # The connection is gone (server crashed, session dropped): an infrastructure
                # failure for the caller, not a tool result for the model to retry.
                raise ConnectionError(f"MCP connection lost during {self.definition.name}: "
                                      f"{exc}") from exc
            # The server answered with a JSON-RPC error (e.g. the action was refused because the
            # session is paused or awaiting a local confirmation): the model sees it and decides.
            return [Text(f"{self.definition.name}: server error: {exc}")], True
        return result_parts(result)


def connect_mcp(url: McpServer, allow: Sequence[str] | None = None, timeout_s: float = 300.0,
                tool_factory: Any = None, headers: Mapping[str, str] | None = None,
                ) -> tuple[McpClient, list[HostTool]]:
    """Connect to an MCP server and wrap its tools as host tools.

    Args:
        url: Server URL (streamable HTTP), or a :class:`StdioServer` to start as a subprocess.
        allow: Tool names to expose; ``None`` exposes every tool. A name the server does not offer
            is an error.
        timeout_s: Per-call timeout.
        tool_factory: ``(client, name, description, input_schema) -> HostTool`` to build each tool;
            defaults to :class:`McpTool`. hiTool passes its own to keep its historical class name.
        headers: Extra HTTP headers for a URL server, such as a bearer token for a server that
            requires login (see :func:`bearer_headers`). Never logged or put in an error message.

    Returns:
        The client (close it after the episode or run; for a stdio server this stops the
        subprocess) and the wrapped tools.
    """
    factory = tool_factory or McpTool
    client = McpClient(url, timeout_s, headers=headers) if headers else McpClient(url, timeout_s)
    try:
        offered: dict[str, Any] = {t.name: t for t in client.list_tools()}
        names = list(offered) if allow is None else list(allow)
        missing = [n for n in names if n not in offered]
        if missing:
            raise ValueError(f"MCP server at {url} does not offer {missing}; "
                             f"it offers {sorted(offered)}")
        tools = [factory(client, n, offered[n].description or n,
                         _attr(offered[n], "input_schema", "inputSchema") or {})
                 for n in names]
    except BaseException:
        client.close()
        raise
    return client, tools


#: Environment variable ``hiagent run --mcp`` reads a bearer token from.
TOKEN_ENV = "HIAGENT_MCP_TOKEN"


def bearer_headers(env: str = TOKEN_ENV) -> dict[str, str] | None:
    """``{"Authorization": "Bearer <token>"}`` from the environment variable ``env``, else ``None``.

    For an MCP server that requires a login token (a hiUI server started with ``--login``, say).
    Read the token from the environment rather than writing it into code or config files.
    """
    import os

    token = os.environ.get(env, "").strip()
    return {"Authorization": f"Bearer {token}"} if token else None


__all__ = ("IMAGE_HINT", "TOKEN_ENV", "McpClient", "McpServer", "McpTool", "StdioServer",
           "bearer_headers", "connect_mcp", "image_params", "resolve_image", "result_parts")
