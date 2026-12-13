"""The ``uni_robot_agent`` agent: uni-robot-agent's Clean tool-call recipe, native over hiRobot/hiTool MCP.

The implementation and its default prompt live together in this folder
(:mod:`~hiagent.agents.uni_robot_agent.agent_uni_robot_agent` and ``prompt_uni_robot_agent.txt``). The
engine is a self-contained copy of the tool-call loop (not an import of
:mod:`hiagent.agents.tool_calls` or :mod:`hiagent.agents.rpent`), so the folder reads on its own.
This module re-exports the public names so callers can write ``from hiagent.agents.uni_robot_agent
import build``.
"""
from __future__ import annotations

from hiagent.agents.uni_robot_agent.agent_uni_robot_agent import (
    OBSERVATION_TOOL,
    LatestObservation,
    UniRobotAgent,
    UniRobotAgentConfig,
    build,
)

__all__ = ("OBSERVATION_TOOL", "LatestObservation", "UniRobotAgent", "UniRobotAgentConfig", "build")
