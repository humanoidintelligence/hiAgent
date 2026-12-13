"""The ``code_writes`` agent: the model writes Python cells that call the robot and tools.

The implementation and its default prompt live together in this folder
(:mod:`~hiagent.agents.code_writes.agent_code_writes` and ``prompt_code_writes.txt``). This module
re-exports the public names so callers can write ``from hiagent.agents.code_writes import
CodeWritesAgent, CodeWritesConfig``.
"""
from __future__ import annotations

from hiagent.agents.code_writes.agent_code_writes import CodeWritesAgent, CodeWritesConfig

__all__ = ("CodeWritesAgent", "CodeWritesConfig")
