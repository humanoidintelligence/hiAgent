"""The ``cap_x`` agent: CaP-X's Code-as-Policies recipe, native on hiAgent's cell engine.

The implementation and its default prompt live together in this folder
(:mod:`~hiagent.agents.cap_x.agent_cap_x` and ``prompt_cap_x.txt``). The engine is a self-contained
copy of the cell loop (not an import of :mod:`hiagent.agents.code_writes`), so the folder reads on
its own. This module re-exports the public names so callers can write ``from hiagent.agents.cap_x
import build``.
"""
from __future__ import annotations

from hiagent.agents.cap_x.agent_cap_x import CapXAgent, CapXConfig, build

__all__ = ("CapXAgent", "CapXConfig", "build")
