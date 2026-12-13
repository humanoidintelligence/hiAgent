"""The ``roboharness`` agent: RoboHarness's "robot is a coding project" workspace recipe.

The implementation and its default prompt live together in this folder
(:mod:`~hiagent.agents.roboharness.agent_roboharness` and ``prompt_roboharness.txt``). The engine is a
self-contained copy of the coding-agent loop (not an import of :mod:`hiagent.agents.shell_runs`), so
the folder reads on its own. This module re-exports the public names so callers can write ``from
hiagent.agents.roboharness import build``.
"""
from __future__ import annotations

from hiagent.agents.roboharness.agent_roboharness import (
    RoboharnessAgent,
    RoboharnessConfig,
    build,
)

__all__ = ("RoboharnessAgent", "RoboharnessConfig", "build")
