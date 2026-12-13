"""The ``gpt_as_policy`` agent: a model vets a VLA's action chunk, native over hiRobot/hiVLA MCP.

The implementation and its default prompt live together in this folder
(:mod:`~hiagent.agents.gpt_as_policy.agent_gpt_as_policy` and ``prompt_gpt_as_policy.txt``). The
engine is a self-contained copy of the tool-call loop (not an import of
:mod:`hiagent.agents.tool_calls` or :mod:`hiagent.agents.rpent`), so the folder reads on its own.
This module re-exports the public names so callers can write ``from hiagent.agents.gpt_as_policy
import build``.
"""
from __future__ import annotations

from hiagent.agents.gpt_as_policy.agent_gpt_as_policy import (
    OBSERVATION_TOOL,
    GptAsPolicyAgent,
    GptAsPolicyConfig,
    LatestObservation,
    build,
)

__all__ = ("OBSERVATION_TOOL", "GptAsPolicyAgent", "GptAsPolicyConfig", "LatestObservation", "build")
