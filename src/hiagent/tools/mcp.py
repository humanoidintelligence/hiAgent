"""A generic MCP server as host tools for an agent.

hiAgent reaches robot bodies and perception over MCP (DESIGN.md section 2). This module is the
transport-neutral core: :func:`connect_mcp` opens one streamable-HTTP client to any MCP server,
lists its tools and wraps the allowed ones as :class:`~hiagent.tools.base.HostTool`. hiTool
(``tools/hitool.py``) and the native robot agent both build on it; nothing here is hiTool- or
robot-specific.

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
from typing import Any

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


class McpClient:
    """One MCP connection to a server over streamable HTTP.

    Args:
        url: Server URL.
        timeout_s: Per-call timeout.
    """

    def __init__(self, url: str, timeout_s: float = 300.0) -> None:
        self.url = url
        self.timeout_s = timeout_s
        self._loop = _Loop()
        self._session: Any = None
        self._stack: Any = None
        try:
            self._loop.run(self._open(), timeout=30)
        except BaseException:
            self._loop.stop()
            raise

    async def _open(self) -> None:
        from contextlib import AsyncExitStack

        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        self._stack = AsyncExitStack()
        streams = await self._stack.enter_async_context(streamable_http_client(self.url))
        read, write = streams[0], streams[1]
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        await self._session.initialize()

    def list_tools(self) -> list[Any]:
        result = self._loop.run(self._session.list_tools(), timeout=30)
        return list(result.tools)

    def call(self, name: str, arguments: Mapping[str, Any]) -> Any:
        return self._loop.run(self._session.call_tool(name, dict(arguments)),
                              timeout=self.timeout_s)

    def close(self) -> None:
        if self._stack is not None:
            try:
                self._loop.run(self._stack.aclose(), timeout=10)
            except Exception:  # noqa: BLE001, S110 - closing a dead connection
                pass
            self._stack = None
        self._loop.stop()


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
        return result_parts(self.client.call(self.definition.name, resolved))


def connect_mcp(url: str, allow: Sequence[str] | None = None, timeout_s: float = 300.0,
                tool_factory: Any = None) -> tuple[McpClient, list[HostTool]]:
    """Connect to an MCP server and wrap its tools as host tools.

    Args:
        url: Server URL.
        allow: Tool names to expose; ``None`` exposes every tool. A name the server does not offer
            is an error.
        timeout_s: Per-call timeout.
        tool_factory: ``(client, name, description, input_schema) -> HostTool`` to build each tool;
            defaults to :class:`McpTool`. hiTool passes its own to keep its historical class name.

    Returns:
        The client (close it after the episode or run) and the wrapped tools.
    """
    factory = tool_factory or McpTool
    client = McpClient(url, timeout_s)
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


__all__ = ("IMAGE_HINT", "McpClient", "McpTool", "connect_mcp", "image_params", "resolve_image",
           "result_parts")
