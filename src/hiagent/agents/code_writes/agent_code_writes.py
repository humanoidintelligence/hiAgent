"""The ``code_writes`` cell agent: the model writes Python cells that call the robot and tools.

The HexaShell style. Each turn the model calls the ``python`` host tool with
a cell; the cell runs in a confined persistent kernel and reaches the robot through a ``robot``
proxy whose calls are forwarded to the task's :class:`~hiagent.run.Bridge`. The episode ends when
the model calls ``finish`` or a budget runs out. The driving is the shared tool loop
(:mod:`hiagent.agents._loop`); this class wires a kernel, a session and the prompt to it. The
default prompt lives beside this module as ``prompt_code_writes.txt`` (see :func:`_default_prompt`).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from hiagent.agents._loop import run_tool_loop
from hiagent.backends.model.base import Backend, Text
from hiagent.sandbox.host import Kernel, Stop
from hiagent.tools.builtin import FinishTool
from hiagent.tools.builtin.python import PythonCellTool
from hiagent.types import EpisodeContext


def _default_prompt() -> str:
    """The cell prompt, read from ``prompt_code_writes.txt`` beside this module."""
    return resources.files(__package__).joinpath("prompt_code_writes.txt").read_text()


@dataclass
class CodeWritesConfig:
    """Settings of the cell agent."""

    cpu_s: float = 120.0
    idle_s: float = 150.0
    total_s: float = 1800.0
    max_cells: int | None = 40

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> CodeWritesConfig:
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown cell agent settings: {sorted(unknown)}")
        return cls(**data)


class CodeWritesAgent:
    """The cell agent bound to one backend. Run it with :meth:`run_episode` (via ``hiagent.run``)."""


    def __init__(self, backend: Backend, prompt: str | None = None,
                 config: CodeWritesConfig | None = None, agent_id: str = "code_writes") -> None:
        self.backend = backend
        self.prompt = prompt or _default_prompt()
        self.config = config or CodeWritesConfig()
        self.agent_id = agent_id

    def run_episode(self, context: EpisodeContext, bridge: Any, *, limits: Any = None,
                    cancel: Any = None, workspace: Any = None,
                    tools: Sequence[Any] = ()) -> dict[str, Any]:
        """Drive one episode: write cells against ``bridge`` until finish or budget."""
        ws_root = self._workspace_root(workspace)

        def dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            if cancel is not None and getattr(cancel, "cancelled", False):
                raise Stop("cancelled")
            if bridge.done():
                raise Stop("the episode is over")
            return bridge.call(name, args, kwargs)

        kernel = Kernel(ws_root, dispatch, cpu_s=self.config.cpu_s, idle_s=self.config.idle_s,
                        total_s=self.config.total_s)
        python = PythonCellTool(kernel)
        finish = FinishTool()
        host_tools = {python.definition.name: python, finish.definition.name: finish}
        observation = bridge.observe()
        max_calls = self._max_calls(limits)
        wall = getattr(limits, "wall_clock_s", None)
        session = self.backend.open(self.system_prompt(), [t.definition for t in host_tools.values()])
        try:
            loop = run_tool_loop(session, host_tools, [Text(observation.instruction)],
                                 observation=observation, cancel=cancel, max_calls=max_calls,
                                 wall_clock_s=wall)
        finally:
            kernel.close()
            session.close()
        return {"agent": self.agent_id, "backend": self.backend.name,
                "answer": loop.answer, "stop_reason": loop.stop_reason,
                "usage": loop.usage.to_dict(), "calls": loop.calls, "events": loop.events,
                "sandbox": kernel.sandbox_note, "finish": finish.declared}

    def system_prompt(self) -> str:
        return self.prompt

    def _max_calls(self, limits: Any) -> int | None:
        limit = getattr(limits, "max_policy_calls", None)
        if self.config.max_cells is None:
            return limit
        return self.config.max_cells if limit is None else min(limit, self.config.max_cells)

    def _workspace_root(self, workspace: Any) -> Path:
        if workspace is None:
            import tempfile
            return Path(tempfile.mkdtemp(prefix="hiagent-cell-"))
        run_dir = getattr(workspace, "run_dir", None)
        if callable(run_dir):
            return run_dir("code_writes")
        return Path(workspace)


__all__ = ("CodeWritesAgent", "CodeWritesConfig")
