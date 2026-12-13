"""The ``openeta`` agent: OpenETA stage-2's discover-first MCP recipe, native over hiRobot/hiTool MCP.

The implementation and its default prompt live together in this folder
(:mod:`~hiagent.agents.openeta.agent_openeta` and ``prompt_openeta.txt``). The engine is a
self-contained copy of the tool-call loop (not an import of :mod:`hiagent.agents.tool_calls` or
:mod:`hiagent.agents.rpent`), so the folder reads on its own. This module re-exports the public
names so callers can write ``from hiagent.agents.openeta import build``.
"""
from __future__ import annotations

from hiagent.agents.openeta.agent_openeta import (
    OBSERVATION_TOOL,
    LatestObservation,
    OpenetaAgent,
    OpenetaConfig,
    build,
)

__all__ = ("OBSERVATION_TOOL", "LatestObservation", "OpenetaAgent", "OpenetaConfig", "build")
