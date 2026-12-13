"""The ``roborsi`` agent: SenseNova-RoboRSI's discover-first recipe, native over hiRobot/hiTool MCP.

The implementation and its default prompt live together in this folder
(:mod:`~hiagent.agents.roborsi.agent_roborsi` and ``prompt_roborsi.txt``). The engine is a
self-contained copy of the tool-call loop (not an import of :mod:`hiagent.agents.tool_calls` or
:mod:`hiagent.agents.rpent`), so the folder reads on its own. This module re-exports the public names
so callers can write ``from hiagent.agents.roborsi import build``.
"""
from __future__ import annotations

from hiagent.agents.roborsi.agent_roborsi import (
    OBSERVATION_TOOL,
    LatestObservation,
    RoborsiAgent,
    RoborsiConfig,
    build,
)

__all__ = ("OBSERVATION_TOOL", "LatestObservation", "RoborsiAgent", "RoborsiConfig", "build")
