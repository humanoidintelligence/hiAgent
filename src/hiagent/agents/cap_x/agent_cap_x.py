"""The ``cap_x`` agent: Code-as-Policies, the model writes Python cells that call the robot/tools.

This is CaP-X's *recipe* — the Code-as-Policies control loop (CaP-X, NVIDIA / UC Berkeley / Stanford
/ CMU) ported onto
hiAgent's own engine. It is not CaP-X's code: the loop, kernel, cell scheduling and cancellation are
hiAgent's (:func:`~hiagent.agents._loop.run_tool_loop` plus the confined
:class:`~hiagent.sandbox.host.Kernel`), so there is no CaP-X dependency and no upstream subprocess.
Only the base Code-as-Policies recipe is wired here; CaP-Agent0's visual-diff / skill-distillation /
ensemble extensions are intentionally left out (they wait on a cross-run verify loop hiAgent does not
have yet).

What carries over is the prompt (``prompt_cap_x.txt`` beside this module): each turn the model writes
one Python cell that composes robot and perception primitives, discovers the body at runtime, and
never hard-codes camera names or an action layout. That is the whole agent.

Self-contained by design: this module keeps its own copy of the cell engine (:class:`CapXAgent`)
rather than importing :mod:`hiagent.agents.code_writes`, so each agent folder reads top to bottom on
its own (the transformers single-file convention). The only shared machinery is the turn pump
:func:`~hiagent.agents._loop.run_tool_loop`.

The cell runs in a confined persistent kernel and reaches the robot through a ``robot`` proxy whose
calls are forwarded to the task's :class:`~hiagent.run.Bridge`. The episode ends when the model calls
``finish`` or a budget runs out.

Source: CaP-X, https://github.com/capgym/cap-x (MIT; arXiv:2603.22435).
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
    """The Code-as-Policies prompt, read from ``prompt_cap_x.txt`` beside this module."""
    return resources.files(__package__).joinpath("prompt_cap_x.txt").read_text()


@dataclass
class CapXConfig:
    """Settings of the CaP-X cell agent."""

    cpu_s: float = 120.0
    idle_s: float = 150.0
    total_s: float = 1800.0
    max_cells: int | None = 40

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> CapXConfig:
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown cap_x agent settings: {sorted(unknown)}")
        return cls(**data)


class CapXAgent:
    """The CaP-X cell agent bound to one backend. Run it with :meth:`run_episode` (via ``hiagent.run``)."""


    def __init__(self, backend: Backend, prompt: str | None = None,
                 config: CapXConfig | None = None, agent_id: str = "cap_x") -> None:
        self.backend = backend
        self.prompt = prompt or _default_prompt()
        self.config = config or CapXConfig()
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
            return Path(tempfile.mkdtemp(prefix="hiagent-cap-x-"))
        run_dir = getattr(workspace, "run_dir", None)
        if callable(run_dir):
            return run_dir("cap_x")
        return Path(workspace)


def build(backend: Backend, prompt: str | None = None, config: Mapping[str, Any] | None = None,
          tools: Sequence[Any] = (), agent_id: str = "cap_x") -> CapXAgent:
    """Build the ``cap_x`` agent bound to ``backend``. Tools are reached from the cells it writes.

    The default prompt is the Code-as-Policies recipe in ``prompt_cap_x.txt`` beside this module
    (hard-codes no camera names or action layout; the model discovers the body at runtime), loaded
    lazily by :func:`_default_prompt`.
    """
    del tools  # the cell reaches the robot/tools through the ``robot`` proxy, not bound at build time
    return CapXAgent(
        backend,
        prompt=prompt,
        config=CapXConfig.from_mapping(config or {}),
        agent_id=agent_id,
    )


__all__ = ("CapXAgent", "CapXConfig", "build")
