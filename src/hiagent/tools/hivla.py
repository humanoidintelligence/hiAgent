"""hiVLA's MCP tools as host tools for an agent.

hiAgent and hiVLA share only MCP (DESIGN.md section 2). hiVLA is the same shape as hiTool: a
read-only model server that only *returns* a result and never moves the robot. Its ``predict_actions``
tool hands back one action chunk a VLA proposed for the current observation; the agent decides
whether to execute it (by calling hiRobot's ``send_actions``), ask again, or adjust. That vet-the-
chunk loop is the ``gpt_as_policy`` agent.

This module is a thin specialization of the generic connector in :mod:`hiagent.tools.mcp`, exactly
like :mod:`hiagent.tools.hitool`: :func:`connect` opens a client to a hiVLA gateway over streamable
HTTP, lists its tools and wraps the allowed ones as host tools. Results come back as text plus, when
the server annotates a frame, image content.

Image arguments and the ``camera:``/``image:`` reference convention live in
:mod:`hiagent.tools.mcp`; hiVLA only pins the default gateway URL (``:8766``, one past hiTool's
``:8765`` so the two can run side by side; proposed) and keeps ``HiVlaClient``/``HiVlaTool`` names
parallel to hiTool's. Requires ``pip install 'hiagent[mcp]'``.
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

DEFAULT_URL = "http://127.0.0.1:8766/mcp"

#: hiVLA's client and tool are the generic ones; the aliases keep names parallel to hiTool's for
#: callers and tests.
HiVlaClient = McpClient
HiVlaTool = McpTool


def connect(url: str = DEFAULT_URL, allow: Sequence[str] | None = None,
            timeout_s: float = 300.0) -> tuple[McpClient, list[HostTool]]:
    """Connect to a hiVLA gateway and wrap its tools.

    Args:
        url: Gateway URL.
        allow: Tool names to expose; ``None`` exposes every tool. A name not offered by the
            gateway is an error.
        timeout_s: Per-call timeout.

    Returns:
        The client (close it after the episode or run) and the wrapped tools.
    """
    return connect_mcp(url, allow=allow, timeout_s=timeout_s)


__all__ = ("DEFAULT_URL", "HiVlaClient", "HiVlaTool", "connect", "resolve_image", "result_parts")
