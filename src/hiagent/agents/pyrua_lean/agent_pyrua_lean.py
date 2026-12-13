"""The ``pyrua_lean`` agent: PyRUA-Lean's lean program-as-policy recipe, native on hiAgent's cell engine.

This is PyRUA-Lean's *recipe* — the "write Python as the policy" control loop (PyRUA-Lean, DAGroup-PKU,
Apache-2.0, arXiv:2610.01939) ported onto hiAgent's own engine. It is not PyRUA-Lean's code: the loop,
kernel, cell scheduling and cancellation are hiAgent's (:func:`~hiagent.agents._loop.run_tool_loop`
plus the confined :class:`~hiagent.sandbox.host.Kernel`), so there is no ``pyrualean`` dependency, no
``mcp<2`` pin, and no host-process ``exec`` (PyRUA-Lean runs cells in the host process; hiAgent runs
them in a confined subprocess kernel). PyRUA-Lean's ``robo`` classes mirror RPent's tool schemas and
call RPent's Toolkit behind the scenes; none of that is reused here — the ``robot`` proxy forwards to
the task's :class:`~hiagent.run.Bridge`, i.e. hiRobot/hiTool over MCP.

What carries over is the prompt (``prompt_pyrua_lean.txt`` beside this module): the lean habit of
composing several robot and perception primitives, with local checks and retries, into *one* Python
cell rather than issuing one tool call per turn — PyRUA-Lean's reported win over tool calling (fewer
LLM turns, ~65% fewer input tokens at a higher success rate). The persistent namespace lets the model
build up state across cells, and the body is discovered at runtime (no hard-coded camera names,
observation keys or action layout). That is the whole agent.

Scope: only the base lean program-as-policy recipe is wired. PyRUA-Lean's trained Coder-4B rollout,
its ``run_program`` whole-file mode, and its RPent-backed geometry/motion primitives
(``back_project`` / ``locate`` / ``move_to`` with IK) are not reimplemented here — the first wants an
OpenAI-compatible backend hiAgent does not have yet, and the geometry/move-to-pose primitives wait on
hi-stack gaps). The agent reaches whatever the
attached robot/perception tools expose and discovers them at runtime instead.

Self-contained by design: this module keeps its own copy of the cell engine (:class:`PyruaLeanAgent`)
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
    """PyRUA-Lean's lean program-as-policy prompt, read from ``prompt_pyrua_lean.txt`` beside this module."""
    return resources.files(__package__).joinpath("prompt_pyrua_lean.txt").read_text()


@dataclass
class PyruaLeanConfig:
    """Settings of the PyRUA-Lean cell agent."""

    cpu_s: float = 120.0
    idle_s: float = 150.0
    total_s: float = 1800.0
    max_cells: int | None = 40

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> PyruaLeanConfig:
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown pyrua_lean agent settings: {sorted(unknown)}")
        return cls(**data)


class PyruaLeanAgent:
    """The PyRUA-Lean cell agent bound to one backend. Run it with :meth:`run_episode` (via ``hiagent.run``)."""

    def __init__(self, backend: Backend, prompt: str | None = None,
                 config: PyruaLeanConfig | None = None, agent_id: str = "pyrua_lean") -> None:
        self.backend = backend
        self.prompt = prompt or _default_prompt()
        self.config = config or PyruaLeanConfig()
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
            return Path(tempfile.mkdtemp(prefix="hiagent-pyrua-lean-"))
        run_dir = getattr(workspace, "run_dir", None)
        if callable(run_dir):
            return run_dir("pyrua_lean")
        return Path(workspace)


def build(backend: Backend, prompt: str | None = None, config: Mapping[str, Any] | None = None,
          tools: Sequence[Any] = (), agent_id: str = "pyrua_lean") -> PyruaLeanAgent:
    """Build the ``pyrua_lean`` agent bound to ``backend``. Tools are reached from the cells it writes.

    The default prompt is PyRUA-Lean's lean program-as-policy recipe in ``prompt_pyrua_lean.txt``
    beside this module (hard-codes no camera names or action layout; the model discovers the body at
    runtime), loaded lazily by :func:`_default_prompt`.
    """
    del tools  # the cell reaches the robot/tools through the ``robot`` proxy, not bound at build time
    return PyruaLeanAgent(
        backend,
        prompt=prompt,
        config=PyruaLeanConfig.from_mapping(config or {}),
        agent_id=agent_id,
    )


__all__ = ("PyruaLeanAgent", "PyruaLeanConfig", "build")
