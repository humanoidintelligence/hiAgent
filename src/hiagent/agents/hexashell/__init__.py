"""The ``hexashell`` agent: HexaShell's cell recipe, native on hiAgent's cell engine.

The implementation and its default prompt live together in this folder
(:mod:`~hiagent.agents.hexashell.agent_hexashell` and ``prompt_hexashell.txt``). The engine is a
self-contained copy of the cell loop (not an import of :mod:`hiagent.agents.code_writes` or
:mod:`hiagent.agents.cap_x`), so the folder reads on its own. This module re-exports the public names
so callers can write ``from hiagent.agents.hexashell import build``.
"""
from __future__ import annotations

from hiagent.agents.hexashell.agent_hexashell import HexashellAgent, HexashellConfig, build

__all__ = ("HexashellAgent", "HexashellConfig", "build")
