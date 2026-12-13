"""The ``zetta`` agent: Zetta-Embodiment's base discover-first recipe, native over hiRobot/hiTool MCP.

The implementation and its default prompt live together in this folder
(:mod:`~hiagent.agents.zetta.agent_zetta` and ``prompt_zetta.txt``). The engine is a self-contained
copy of the tool-call loop (not an import of :mod:`hiagent.agents.tool_calls` or
:mod:`hiagent.agents.rpent`), so the folder reads on its own. Zetta's in-execution critic / online
evolution layer is not reproduced (it needs an action-chunk-mid-execution hook hiAgent's engine does
not have yet); this ports the base recipe only. This module re-exports the public names so callers
can write ``from hiagent.agents.zetta import build``.
"""
from __future__ import annotations

from hiagent.agents.zetta.agent_zetta import (
    OBSERVATION_TOOL,
    LatestObservation,
    ZettaAgent,
    ZettaConfig,
    build,
)

__all__ = ("OBSERVATION_TOOL", "LatestObservation", "ZettaAgent", "ZettaConfig", "build")
