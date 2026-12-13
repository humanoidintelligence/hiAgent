"""The ``rpent`` agent: RPent's discover-first recipe, native over hiRobot/hiTool MCP.

The implementation and its default prompt live together in this folder
(:mod:`~hiagent.agents.rpent.agent_rpent` and ``prompt_rpent.txt``). The engine is a self-contained
copy of the tool-call loop (not an import of :mod:`hiagent.agents.tool_calls`), so the folder reads
on its own. This module re-exports the public names so callers can write ``from hiagent.agents.rpent
import build``.
"""
from __future__ import annotations

from hiagent.agents.rpent.agent_rpent import (
    OBSERVATION_TOOL,
    LatestObservation,
    RpentAgent,
    RpentConfig,
    build,
)

__all__ = ("OBSERVATION_TOOL", "LatestObservation", "RpentAgent", "RpentConfig", "build")
