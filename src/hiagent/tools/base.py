"""The host-tool base class: a tool an agent runs in the host when the model calls it.

An agent hands the model a set of :class:`HostTool` objects (hiTool tools over MCP, the ``python``
cell, the shell/file tools, ``finish``/``spawn_agent``, …). Each pairs a
:class:`~hiagent.backends.model.base.ToolDef` the model sees with a :meth:`~HostTool.call` the host
runs. This lives in :mod:`hiagent.tools` because the tools are what implement it; agents import it
from here, so ``tools`` does not depend on ``agents``.
"""
from __future__ import annotations

from typing import Any

from hiagent.backends.model.base import Part, ToolDef
from hiagent.types import Observation


class HostTool:
    """A tool the agent runs in the host when the model calls it (e.g. a hiTool tool).

    Subclasses (or :func:`hiagent.tools.hitool.connect`) provide :attr:`definition` and
    :meth:`call`.
    """

    definition: ToolDef

    def call(self, arguments: Any, observation: Observation) -> tuple[list[Part], bool]:
        """Run the tool; return the result parts and whether it failed."""
        raise NotImplementedError


__all__ = ("HostTool",)
