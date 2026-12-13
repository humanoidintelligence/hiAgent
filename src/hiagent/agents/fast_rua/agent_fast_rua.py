"""The ``fast_rua`` agent: Fast-RUA's cell recipe, native on hiAgent's cell engine.

This is Fast-RUA's *recipe* — a real-time robot-use loop where the model writes one Python cell per
step that composes robot and perception primitives (Fast-RUA, RobotEra; arXiv 2612.06021,
https://github.com/roboterax/Fast-RUA, Apache-2.0) — ported onto hiAgent's own engine. It is not Fast-RUA's code:
the loop, kernel, cell scheduling and cancellation are hiAgent's
(:func:`~hiagent.agents._loop.run_tool_loop` plus the confined :class:`~hiagent.sandbox.host.Kernel`),
so there is no Fast-RUA dependency and no upstream subprocess.

Fast-RUA's harness is a fork of HexaShell (``harness/NOTICE`` names HexaShell; the cell loop and the
``robot`` primitive style trace back through HexaShell to PyRUA-Lean), so what carries over here is a
HexaShell-lineage cell recipe. Fast-RUA's own additions — the self-trained Qwen models, the GRPO RL,
the SFT traces and the DFlash speculative-decoding vLLM serving that make its decisions real-time —
are a trained model and infrastructure, not a control recipe, so they do not port onto this engine.

What carries over is the prompt (``prompt_fast_rua.txt`` beside this module): each turn the model
writes one Python cell that composes robot and perception primitives, works step by step (look,
decide, act, check), and discovers the body at runtime rather than hard-coding camera names or an
action layout. That is the whole agent.

Self-contained by design: this module keeps its own copy of the cell engine (:class:`FastRuaAgent`)
rather than importing :mod:`hiagent.agents.code_writes` or :mod:`hiagent.agents.cap_x`, so each agent
folder reads top to bottom on its own (the transformers single-file convention). The only shared
machinery is the turn pump :func:`~hiagent.agents._loop.run_tool_loop`.

The cell runs in a confined persistent kernel and reaches the robot through a ``robot`` proxy whose
calls are forwarded to the task's :class:`~hiagent.run.Bridge`. The episode ends when the model calls
``finish`` or a budget runs out.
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
    """Fast-RUA's cell recipe prompt, read from ``prompt_fast_rua.txt`` beside this module."""
    return resources.files(__package__).joinpath("prompt_fast_rua.txt").read_text()


@dataclass
class FastRuaConfig:
    """Settings of the Fast-RUA cell agent.

    Defaults follow Fast-RUA's harness (``runtime/episode.py``: ``max_turns=100``,
    ``budget_s=5400``); the kernel timeouts match hiAgent's cell engine.
    """

    cpu_s: float = 120.0
    idle_s: float = 150.0
    total_s: float = 5400.0
    max_cells: int | None = 100

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> FastRuaConfig:
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown fast_rua agent settings: {sorted(unknown)}")
        return cls(**data)


class FastRuaAgent:
    """The Fast-RUA cell agent bound to one backend. Run it with :meth:`run_episode` (via ``hiagent.run``)."""

    def __init__(self, backend: Backend, prompt: str | None = None,
                 config: FastRuaConfig | None = None, agent_id: str = "fast_rua") -> None:
        self.backend = backend
        self.prompt = prompt or _default_prompt()
        self.config = config or FastRuaConfig()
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
            return Path(tempfile.mkdtemp(prefix="hiagent-fast-rua-"))
        run_dir = getattr(workspace, "run_dir", None)
        if callable(run_dir):
            return run_dir("fast_rua")
        return Path(workspace)


def build(backend: Backend, prompt: str | None = None, config: Mapping[str, Any] | None = None,
          tools: Sequence[Any] = (), agent_id: str = "fast_rua") -> FastRuaAgent:
    """Build the ``fast_rua`` agent bound to ``backend``. Tools are reached from the cells it writes.

    The default prompt is Fast-RUA's cell recipe in ``prompt_fast_rua.txt`` beside this module
    (hard-codes no camera names or action layout; the model discovers the body at runtime), loaded
    lazily by :func:`_default_prompt`.
    """
    del tools  # the cell reaches the robot/tools through the ``robot`` proxy, not bound at build time
    return FastRuaAgent(
        backend,
        prompt=prompt,
        config=FastRuaConfig.from_mapping(config or {}),
        agent_id=agent_id,
    )


__all__ = ("FastRuaAgent", "FastRuaConfig", "build")
