"""The ``tool_calls`` agent: the model drives a robot through MCP tools one call at a time.

The implementation and its default prompt live together in this folder
(:mod:`~hiagent.agents.tool_calls.agent_tool_calls` and ``prompt_tool_calls.txt``). This module
re-exports the public names so callers can write ``from hiagent.agents.tool_calls import
ToolCallsAgent, build``.
"""
from __future__ import annotations

from hiagent.agents.tool_calls.agent_tool_calls import (
    OBSERVATION_TOOL,
    LatestObservation,
    ToolCallsAgent,
    ToolCallsConfig,
    build,
)

__all__ = ("OBSERVATION_TOOL", "LatestObservation", "ToolCallsAgent", "ToolCallsConfig", "build")
