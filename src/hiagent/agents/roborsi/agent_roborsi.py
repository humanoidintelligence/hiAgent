"""The ``roborsi`` agent: SenseNova-RoboRSI's discover-first recipe, native over hiRobot/hiTool MCP.

This is SenseNova-RoboRSI's *recipe* — a discover-first control loop that reaches the body through
the hiRobot MCP contract and perception through hiTool — ported onto hiAgent's own engine. It is not
RoboRSI's code: the loop, tool scheduling, retries and cancellation are hiAgent's
(:func:`~hiagent.agents._loop.run_tool_loop` plus the backend), so there is no ``roborsi`` dependency,
no ``mcp`` pin, and no subprocess. RoboRSI is RPent's successor/sibling and shares RPent's shape (a
planner backend driving a per-environment Toolkit one tool call at a time); the parts it adds on top
are not reimplemented here. RoboRSI's distinctive angle is recursive self-improvement (RSI): a human
rewrites the harness across rounds and a teacher's accepted trajectories fine-tune the model, with a
gate that keeps a new version only if it is no worse on a fixed validation set. That improvement loop
is a training/campaign process, not agent code — the repository ships no automated RSI loop — so what
a single episode carries over is the discover-first recipe below. RoboRSI's "VLA × Code as Policy"
variant (vet a VLA proposal, then write code for the target pose) is a separate shape; the
proposal-vetting half already lives in :mod:`hiagent.agents.gpt_as_policy`, and the code half waits on
the cell runtime, so neither is wired here.

Source: SenseNova-RoboRSI, https://github.com/OpenSenseNova/SenseNova-RoboRSI (Apache-2.0; see
arXiv:2610.22471).

What carries over is the prompt (``prompt_roborsi.txt`` beside this module): name only MCP tools,
discover the body at runtime with ``describe_robot``, never assume camera names, observation keys or
an action layout, and record what works as reusable experience. That is the whole agent.

Self-contained by design: this module keeps its own copy of the tool-call engine
(:class:`RoborsiAgent` and the observation holder) rather than importing
:mod:`hiagent.agents.tool_calls` or :mod:`hiagent.agents.rpent`, so each agent folder reads top to
bottom on its own (the transformers single-file convention). The only shared machinery is the turn
pump :func:`~hiagent.agents._loop.run_tool_loop`.

The caller supplies the MCP tools via ``hiagent.run.run(..., tools=[...])``: a hiRobot server's body
tools (``describe_robot`` / ``get_observation`` / ``send_actions`` / …) and, when present, a hiTool
perception server's tools. ``finish`` is added by the agent.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any

from hiagent.agents._loop import run_tool_loop
from hiagent.backends.model.base import Backend, Image, Text
from hiagent.tools.base import HostTool
from hiagent.tools.builtin import FinishTool
from hiagent.types import EpisodeContext, Observation

#: Default name of the MCP tool whose result carries the current camera images.
OBSERVATION_TOOL = "get_observation"


def _default_prompt() -> str:
    """RoboRSI's discover-first prompt, read from ``prompt_roborsi.txt`` beside this module."""
    return resources.files(__package__).joinpath("prompt_roborsi.txt").read_text()


@dataclass
class RoborsiConfig:
    """Settings of the roborsi tool-loop agent."""

    max_steps: int | None = 40

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> RoborsiConfig:
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown roborsi agent settings: {sorted(unknown)}")
        return cls(**data)


class LatestObservation(Observation):
    """An :class:`~hiagent.types.Observation` whose images track the last ``get_observation``.

    :func:`~hiagent.tools.mcp.resolve_image` reads ``images`` live, so a perception tool called
    after an observation resolves ``camera:``/``image:`` against the freshest frame. Images are
    keyed by the episode's camera names when known (``EpisodeContext.cameras``), else positionally,
    so ``image:<index>`` always works and ``camera:<name>`` works when the names are known.
    """

    def __init__(self, instruction: str, cameras: Sequence[str] = ()) -> None:
        super().__init__(instruction=instruction, images={})
        self._cameras = tuple(cameras)

    def update(self, images: Sequence[bytes]) -> None:
        fresh: dict[str, bytes] = {}
        for i, data in enumerate(images):
            key = self._cameras[i] if i < len(self._cameras) else f"image_{i}"
            fresh[key] = data
        self.images = fresh


class _CaptureObservation(HostTool):
    """Wrap the observation tool so its returned images land in a :class:`LatestObservation`."""

    def __init__(self, inner: HostTool, holder: LatestObservation) -> None:
        self._inner = inner
        self._holder = holder
        self.definition = inner.definition

    def call(self, arguments: Any, observation: Observation) -> tuple[list[Any], bool]:
        parts, failed = self._inner.call(arguments, observation)
        if not failed:
            images = [p.data for p in parts if isinstance(p, Image)]
            if images:
                self._holder.update(images)
        return parts, failed


class RoborsiAgent:
    """RoboRSI's recipe: drive a robot through MCP host tools until ``finish`` or budget.

    Bind it to a backend and a prompt; run it with :meth:`run_episode` (via ``hiagent.run.run``).
    The caller supplies the MCP tools through ``run(..., tools=[...])`` — a robot server's body
    tools and, optionally, a perception server's tools. ``finish`` is added here. This is the same
    tool-call engine as :class:`hiagent.agents.rpent.RpentAgent`, kept as its own copy so the agent
    folder is self-contained.
    """

    def __init__(self, backend: Backend, prompt: str, config: RoborsiConfig | None = None,
                 agent_id: str = "roborsi", observation_tool: str = OBSERVATION_TOOL) -> None:
        self.backend = backend
        self.prompt = prompt
        self.config = config or RoborsiConfig()
        self.agent_id = agent_id
        self.observation_tool = observation_tool

    def run_episode(self, context: EpisodeContext, bridge: Any = None, *, limits: Any = None,
                    cancel: Any = None, workspace: Any = None,
                    tools: Sequence[Any] = ()) -> dict[str, Any]:
        """Drive one episode: call MCP tools until the model calls ``finish`` or a budget runs out.

        ``bridge`` is the task seam, as for the code-driven agents: its ``observe()`` supplies the task text and
        ``done()`` reports whether the caller's world ended the episode. The robot itself is reached
        through the MCP ``tools``, not through ``bridge.call``.
        """
        instruction = bridge.observe().instruction if bridge is not None else ""
        holder = LatestObservation(instruction, cameras=context.cameras)

        host_tools: dict[str, HostTool] = {}
        for tool in tools:
            name = tool.definition.name
            if name == self.observation_tool:
                tool = _CaptureObservation(tool, holder)
            host_tools[name] = tool
        finish = FinishTool()
        host_tools[finish.definition.name] = finish

        max_calls = self._max_calls(limits)
        wall = getattr(limits, "wall_clock_s", None)
        session = self.backend.open(self.system_prompt(),
                                    [t.definition for t in host_tools.values()])
        try:
            loop = run_tool_loop(session, host_tools, [Text(instruction)],
                                 observation=holder, cancel=cancel, max_calls=max_calls,
                                 wall_clock_s=wall)
        finally:
            session.close()
        return {"agent": self.agent_id, "backend": self.backend.name,
                "answer": loop.answer, "stop_reason": loop.stop_reason,
                "usage": loop.usage.to_dict(), "calls": loop.calls, "events": loop.events,
                "finish": finish.declared}

    def system_prompt(self) -> str:
        return self.prompt

    def _max_calls(self, limits: Any) -> int | None:
        limit = getattr(limits, "max_policy_calls", None)
        if self.config.max_steps is None:
            return limit
        return self.config.max_steps if limit is None else min(limit, self.config.max_steps)


def build(backend: Backend, prompt: str | None = None, config: Mapping[str, Any] | None = None,
          tools: Sequence[Any] = (), agent_id: str = "roborsi") -> RoborsiAgent:
    """Build the ``roborsi`` agent bound to ``backend``. Tools are passed to ``run`` separately.

    The default prompt is the discover-first recipe in ``prompt_roborsi.txt`` beside this module
    (hard-codes no camera names, observation keys or action layout; the model reads them from
    ``describe_robot`` at runtime), loaded lazily by :func:`_default_prompt`.
    """
    del tools  # tools are supplied to hiagent.run.run(...), not bound at build time
    return RoborsiAgent(
        backend,
        prompt=prompt or _default_prompt(),
        config=RoborsiConfig.from_mapping(config or {}),
        agent_id=agent_id,
    )


__all__ = ("OBSERVATION_TOOL", "LatestObservation", "RoborsiAgent", "RoborsiConfig", "build")
