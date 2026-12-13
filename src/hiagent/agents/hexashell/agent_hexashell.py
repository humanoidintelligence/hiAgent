"""The ``hexashell`` agent: HexaShell's cell recipe, native on hiAgent's cell engine.

This is HexaShell's *recipe* — a robot coding-agent control loop where the model writes one Python
cell per step that works a ``robot`` object (HexaFuture, Apache-2.0) — ported onto hiAgent's own
engine. It is not HexaShell's code: the
loop, kernel, cell scheduling and cancellation are hiAgent's
(:func:`~hiagent.agents._loop.run_tool_loop` plus the confined :class:`~hiagent.sandbox.host.Kernel`),
so there is no HexaShell dependency, no ``python -I`` subprocess of its kernel, no restricted-pickle
wire, and no ``mcp``-free simulator coupling. The lineage runs the other way too: hiAgent's own cell
sandbox (``sandbox/``) was modeled on HexaShell's ``kernel/`` (a worker subprocess with the API key
withheld, robot calls routed back to the host), so porting the recipe onto it keeps the same shape.

HexaShell's harness is tied to its benchmarks and simulators through a ``Session`` that binds sim,
motion and perception together, and it has no MCP. What carries over here is only the *recipe*, in
the prompt (``prompt_hexashell.txt`` beside this module): each turn write one Python cell that
composes robot and perception primitives; discover the body at runtime; measure before the arms
move; check every key step before the next; spend the step budget deliberately. HexaShell's per-robot
primitive set (``goto`` / ``measure`` / ``find`` / ``look`` / ``home`` with ``Blocked`` / ``Dropped``
results) depends on hi-stack capabilities not yet built (move-to-pose with execution semantics,
multi-view geometry, MCP depth); the prompt names them as things to discover from what the robot
returns rather than assuming them, so the recipe degrades to whatever tools the caller attaches.

Deliberate difference from upstream: in HexaShell these primitives return contact / grasp-retention /
slip (``Blocked`` / ``Dropped`` / a gripper's ``holding``) as first-class results computed inside its
MuJoCo bench. hiAgent does **not** reproduce those result fields — the robot reaches the cell through
an :class:`~hiagent.tools.mcp_bridge.McpBridge` over hiRobot's MCP tools, whose ``send_actions`` /
``move_to_pose`` receipts carry how far a motion got and why it stopped but no ``contact`` /
``holding`` / ``dropped`` field, and hiAgent does not add such a judgment. These are not planned as
upstream capabilities. The prompt was adjusted to match: it tells the model to read whether a grasp
holds, an object slipped or the arm met contact from a fresh observation (the images and the gripper
opening) after the move, not from a result field.

Self-contained by design: this module keeps its own copy of the cell engine (:class:`HexashellAgent`)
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
    """HexaShell's cell recipe, read from ``prompt_hexashell.txt`` beside this module."""
    return resources.files(__package__).joinpath("prompt_hexashell.txt").read_text()


@dataclass
class HexashellConfig:
    """Settings of the HexaShell cell agent."""

    cpu_s: float = 120.0
    idle_s: float = 150.0
    total_s: float = 1800.0
    max_cells: int | None = 40

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> HexashellConfig:
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown hexashell agent settings: {sorted(unknown)}")
        return cls(**data)


class HexashellAgent:
    """The HexaShell cell agent bound to one backend. Run it with :meth:`run_episode` (via ``hiagent.run``)."""

    def __init__(self, backend: Backend, prompt: str | None = None,
                 config: HexashellConfig | None = None, agent_id: str = "hexashell") -> None:
        self.backend = backend
        self.prompt = prompt or _default_prompt()
        self.config = config or HexashellConfig()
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
            return Path(tempfile.mkdtemp(prefix="hiagent-hexashell-"))
        run_dir = getattr(workspace, "run_dir", None)
        if callable(run_dir):
            return run_dir("hexashell")
        return Path(workspace)


def build(backend: Backend, prompt: str | None = None, config: Mapping[str, Any] | None = None,
          tools: Sequence[Any] = (), agent_id: str = "hexashell") -> HexashellAgent:
    """Build the ``hexashell`` agent bound to ``backend``. Tools are reached from the cells it writes.

    The default prompt is HexaShell's cell recipe in ``prompt_hexashell.txt`` beside this module
    (hard-codes no camera names or action layout; the model discovers the body at runtime), loaded
    lazily by :func:`_default_prompt`.
    """
    del tools  # the cell reaches the robot/tools through the ``robot`` proxy, not bound at build time
    return HexashellAgent(
        backend,
        prompt=prompt,
        config=HexashellConfig.from_mapping(config or {}),
        agent_id=agent_id,
    )


__all__ = ("HexashellAgent", "HexashellConfig", "build")
