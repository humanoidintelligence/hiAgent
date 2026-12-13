"""The ``fast_rua`` agent: Fast-RUA's cell recipe, native on hiAgent's cell engine.

The implementation and its default prompt live together in this folder
(:mod:`~hiagent.agents.fast_rua.agent_fast_rua` and ``prompt_fast_rua.txt``). The engine is a
self-contained copy of the cell loop (not an import of :mod:`hiagent.agents.code_writes` or
:mod:`hiagent.agents.cap_x`), so the folder reads on its own. Fast-RUA's harness is a HexaShell fork,
so this is a HexaShell-lineage cell recipe; its trained Qwen model, RL and serving do not port. This
module re-exports the public names so callers can write ``from hiagent.agents.fast_rua import build``.
"""
from __future__ import annotations

from hiagent.agents.fast_rua.agent_fast_rua import FastRuaAgent, FastRuaConfig, build

__all__ = ("FastRuaAgent", "FastRuaConfig", "build")
