"""A reusable agent: the model drives a robot through MCP tools in a plain tool-call loop.

This is the native form an agent takes on the hi stack once the layers exist: the body is an MCP
server (hiRobot), perception is an MCP server (hiTool), and the agent is a loop that lets a chat
model call those tools and ``finish``. There is no code execution here; the model reaches the robot
by calling ``send_actions`` itself. The turn pump is the shared
:func:`~hiagent.agents._loop.run_tool_loop`.

:class:`ToolCallsAgent` is recipe-agnostic: a concrete agent is this class plus a prompt. The
``tool_calls`` agent is this class with a general default prompt (:func:`build`); ``rpent`` (see
:mod:`hiagent.agents.rpent`) reuses the same engine with RPent's discover-first prompt, but keeps
its own self-contained copy rather than importing it. That is the point of the layering — a new
agent is a prompt and a tool list, not a new harness.

The one mechanism this adds over a bare loop is a :class:`LatestObservation` holder. ``get_observation``
returns camera images in its result; the holder captures them so a later perception call can refer
to an image by ``camera:<name>`` or ``image:<index>`` (resolved by
:func:`hiagent.tools.mcp.resolve_image`) instead of copying bytes. Any MCP perception tool gets this
for free.

The default prompt lives beside this module as ``prompt_tool_calls.txt`` and is loaded by
:func:`_default_prompt`.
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
    """The general tool-calls prompt, read from ``prompt_tool_calls.txt`` beside this module."""
    return resources.files(__package__).joinpath("prompt_tool_calls.txt").read_text()


@dataclass
class ToolCallsConfig:
    """Settings of the MCP tool-loop agent."""

    max_steps: int | None = 40

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ToolCallsConfig:
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown mcp-agent agent settings: {sorted(unknown)}")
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


class ToolCallsAgent:
    """A agent: drive a robot through MCP host tools until ``finish`` or budget.

    Bind it to a backend and a prompt; run it with :meth:`run_episode` (via ``hiagent.run.run``).
    The caller supplies the MCP tools through ``run(..., tools=[...])`` — a robot server's body
    tools and, optionally, a perception server's tools. ``finish`` is added here.
    """


    def __init__(self, backend: Backend, prompt: str, config: ToolCallsConfig | None = None,
                 agent_id: str = "tool_calls_agent", observation_tool: str = OBSERVATION_TOOL) -> None:
        self.backend = backend
        self.prompt = prompt
        self.config = config or ToolCallsConfig()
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
                "tool_stats": loop.tool_stats, "finish": finish.declared}

    def system_prompt(self) -> str:
        return self.prompt

    def _max_calls(self, limits: Any) -> int | None:
        limit = getattr(limits, "max_policy_calls", None)
        if self.config.max_steps is None:
            return limit
        return self.config.max_steps if limit is None else min(limit, self.config.max_steps)


def build(backend: Backend, prompt: str | None = None, config: Mapping[str, Any] | None = None,
          tools: Sequence[Any] = (), agent_id: str = "tool_calls") -> ToolCallsAgent:
    """Build the ``tool_calls`` agent: :class:`ToolCallsAgent` with a general default prompt.

    The default prompt is the recipe-agnostic text in ``prompt_tool_calls.txt`` beside this module
    (call the attached tools one at a time until ``finish``), loaded lazily by :func:`_default_prompt`.
    Pass ``prompt`` to override it. Tools are supplied to ``hiagent.run.run(...)``, not bound at build
    time.
    """
    del tools  # tools are supplied to hiagent.run.run(...), not bound at build time
    return ToolCallsAgent(backend, prompt or _default_prompt(),
                          ToolCallsConfig.from_mapping(config or {}), agent_id=agent_id)


__all__ = ("OBSERVATION_TOOL", "LatestObservation", "ToolCallsAgent", "ToolCallsConfig", "build")
