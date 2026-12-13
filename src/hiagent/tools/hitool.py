"""hiTool's MCP tools as host tools for an agent.

hiAgent and hiTool share only MCP (DESIGN.md section 2). This module is a thin specialization of
the generic connector in :mod:`hiagent.tools.mcp`: :func:`connect` opens a client to a hiTool
gateway over streamable HTTP (``http://127.0.0.1:8765/mcp`` by default), lists its tools and
wraps the allowed ones as host tools. The model calls them before ``robot_act``; results go back
as text plus images (hiTool returns an annotated image as MCP image content).

Image arguments and the ``camera:``/``image:`` reference convention live in
:mod:`hiagent.tools.mcp`; hiTool only pins the default gateway URL and keeps the historical
``HiToolClient``/``HiToolTool`` names. Requires ``pip install 'hiagent[mcp]'``.
"""
from __future__ import annotations

from collections.abc import Sequence

from hiagent.tools.base import HostTool
from hiagent.tools.mcp import (
    McpClient,
    McpTool,
    connect_mcp,
    resolve_image,
    result_parts,
)

DEFAULT_URL = "http://127.0.0.1:8765/mcp"

#: hiTool's client and tool are the generic ones; the aliases keep the historical names stable for
#: callers and tests.
HiToolClient = McpClient
HiToolTool = McpTool


def connect(url: str = DEFAULT_URL, allow: Sequence[str] | None = None,
            timeout_s: float = 300.0) -> tuple[McpClient, list[HostTool]]:
    """Connect to a hiTool gateway and wrap its tools.

    Args:
        url: Gateway URL.
        allow: Tool names to expose; ``None`` exposes every tool. A name not offered by the
            gateway is an error.
        timeout_s: Per-call timeout.

    Returns:
        The client (close it after the episode or run) and the wrapped tools.
    """
    return connect_mcp(url, allow=allow, timeout_s=timeout_s)


__all__ = ("DEFAULT_URL", "HiToolClient", "HiToolTool", "connect", "resolve_image", "result_parts")
