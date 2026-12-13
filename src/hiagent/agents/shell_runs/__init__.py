"""The ``shell_runs`` agent: the model works in a persistent workspace with shell and files.

The implementation and its default prompt live together in this folder
(:mod:`~hiagent.agents.shell_runs.agent_shell_runs` and ``prompt_shell_runs.txt``). This module
re-exports the public names so callers can write ``from hiagent.agents.shell_runs import
ShellRunsAgent, ShellRunsConfig``.
"""
from __future__ import annotations

from hiagent.agents.shell_runs.agent_shell_runs import ShellRunsAgent, ShellRunsConfig

__all__ = ("ShellRunsAgent", "ShellRunsConfig")
