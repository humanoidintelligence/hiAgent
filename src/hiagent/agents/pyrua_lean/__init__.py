"""The ``pyrua_lean`` agent: PyRUA-Lean's lean program-as-policy recipe, native on hiAgent's cell engine.

The implementation and its default prompt live together in this folder
(:mod:`~hiagent.agents.pyrua_lean.agent_pyrua_lean` and ``prompt_pyrua_lean.txt``). The engine is a
self-contained copy of the cell loop (not an import of :mod:`hiagent.agents.code_writes` or
:mod:`hiagent.agents.cap_x`), so the folder reads on its own. This module re-exports the public names
so callers can write ``from hiagent.agents.pyrua_lean import build``.
"""
from __future__ import annotations

from hiagent.agents.pyrua_lean.agent_pyrua_lean import PyruaLeanAgent, PyruaLeanConfig, build

__all__ = ("PyruaLeanAgent", "PyruaLeanConfig", "build")
