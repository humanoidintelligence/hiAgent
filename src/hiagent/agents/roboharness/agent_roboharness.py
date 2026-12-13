"""The ``roboharness`` agent: RoboHarness's "robot is a coding project" recipe, native on hiAgent.

This ports RoboHarness's *recipe* — the ``Task = task + harness`` workspace contract where a general
coding agent operates a robot by reading, editing and writing readable Python tools in a persistent
project directory — onto hiAgent's own engine. It is not RoboHarness's code: the loop and the host
tools (``shell`` / ``read_file`` / ``write_file`` / ``edit_file`` / ``spawn_agent``) are hiAgent's
(:func:`~hiagent.agents._loop.run_tool_loop` plus :class:`hiagent.workspace.Workspace`), so there is
no RoboHarness dependency, no Unix-socket ``driver.py``, and no ``claude -p`` subprocess. RoboHarness
delegated the loop and tools to Claude Code's built-in ``Bash``/``Read``/``Glob``/``Grep``/``Skill``;
here the model gets hiAgent's equivalent host tools, so an open model with only a chat endpoint can
run this way without a coding CLI of its own.

hiAgent's own workspace persistence (``skills/`` and ``memory/`` carried across episodes) was modeled
on RoboHarness's workspace contract, so this agent is the recipe coming home to the engine it
inspired. It is the same shape as :mod:`hiagent.agents.shell_runs` (the generic RoboHarness/ASPIRE
coding agent); what makes it ``roboharness`` is the prompt.

What carries over is the prompt (``prompt_roboharness.txt`` beside this module): a robot is a coding
project you enter; read the workspace (``robot_config/``, ``tools/``, ``skills/``, ``perception/``)
before acting; tools are a ladder, not a fence, so read and patch a buggy helper or drop to a custom
IK / joint-level script when a primitive gets stuck; sensor streams live on disk, so read only the
views you need; judge outcomes by the concrete evidence a tool returns, not a generic success flag;
discover the body at runtime rather than assuming an embodiment. That is the whole agent.

Scope: only the recipe runs on hiAgent's engine. RoboHarness's joint-level hardware contract reached
over a Unix socket, its on-disk ``perception/latest.json`` RGB-D streams, and its trained
RoboCoder-27B are not reimplemented here; wiring the body and perception through hiRobot/hiTool
rather than RoboHarness's own driver is a separate, larger integration. The agent reaches whatever
the attached tools and the workspace expose and discovers them at runtime instead.

Deliberate difference from upstream: RoboHarness's own harnesses expose contact / completion / grasp
state as first-class result fields (its Panda port mirrors HexaShell's ``Blocked`` / ``Dropped`` /
``holding``; its ARX harness has a ``check_reach`` tool and ``plan_press_point`` contact planning),
computed inside the simulator. hiAgent does **not** reproduce those — the robot reaches the agent
through hiRobot's MCP tools, whose receipts carry how far a motion got and why it stopped but no
``contact`` / grasp / ``completion`` field, and hiAgent does not add such a judgment. These are not
planned as upstream capabilities. The prompt was adjusted to match: it tells the model to read
contact, a successful grasp or completion from a fresh observation after the move, not from a result
field.

Source: RoboHarness, https://github.com/BinceQu/RoboHarness (MIT; arXiv:2610.14018).

Self-contained by design: this module keeps its own copy of the coding-agent engine
(:class:`RoboharnessAgent`) rather than importing :mod:`hiagent.agents.shell_runs`, so each agent
folder reads top to bottom on its own (the transformers single-file convention). The only shared
machinery is the turn pump :func:`~hiagent.agents._loop.run_tool_loop`.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from hiagent.agents._loop import run_tool_loop
from hiagent.backends.model.base import Backend, Text
from hiagent.tools.builtin import FinishTool, SpawnAgentTool
from hiagent.tools.builtin.shell import EditFileTool, ReadFileTool, ShellTool, WriteFileTool
from hiagent.types import EpisodeContext, Observation


def _default_prompt() -> str:
    """RoboHarness's coding-project prompt, read from ``prompt_roboharness.txt`` beside this module."""
    return resources.files(__package__).joinpath("prompt_roboharness.txt").read_text()


@dataclass
class RoboharnessConfig:
    """Settings of the roboharness coding agent."""

    shell_timeout_s: float = 60.0
    max_steps: int | None = 60
    allow_spawn: bool = True

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> RoboharnessConfig:
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown roboharness agent settings: {sorted(unknown)}")
        return cls(**data)


class RoboharnessAgent:
    """The roboharness coding agent bound to one backend. Run it with :meth:`run_episode`."""

    def __init__(self, backend: Backend, prompt: str | None = None,
                 config: RoboharnessConfig | None = None, agent_id: str = "roboharness",
                 spawn_runner: Any = None) -> None:
        self.backend = backend
        self.prompt = prompt or _default_prompt()
        self.config = config or RoboharnessConfig()
        self.agent_id = agent_id
        self._spawn_runner = spawn_runner

    def run_episode(self, context: EpisodeContext, bridge: Any = None, *, limits: Any = None,
                    cancel: Any = None, workspace: Any = None,
                    tools: Sequence[Any] = ()) -> dict[str, Any]:
        root = self._workspace_root(workspace)
        campaign = bool(getattr(workspace, "has_campaign_state", lambda: False)())
        host_tools: dict[str, Any] = {}
        for tool in (ShellTool(root, timeout_s=self.config.shell_timeout_s),
                     ReadFileTool(root), WriteFileTool(root), EditFileTool(root)):
            host_tools[tool.definition.name] = tool
        for tool in tools:  # extra host tools (e.g. hiTool) the caller supplies
            host_tools[tool.definition.name] = tool
        if self.config.allow_spawn and self._spawn_runner is not None:
            spawn = SpawnAgentTool(self._spawn_runner)
            host_tools[spawn.definition.name] = spawn
        finish = FinishTool()
        host_tools[finish.definition.name] = finish

        observation = bridge.observe() if bridge is not None else Observation(instruction=self._task_text(workspace))
        max_calls = self._max_calls(limits)
        wall = getattr(limits, "wall_clock_s", None)
        session = self.backend.open(self.system_prompt(campaign), [t.definition for t in host_tools.values()])
        try:
            loop = run_tool_loop(session, host_tools, [Text(observation.instruction)],
                                 observation=observation, cancel=cancel, max_calls=max_calls,
                                 wall_clock_s=wall)
        finally:
            session.close()
        return {"agent": self.agent_id, "backend": self.backend.name,
                "answer": loop.answer, "stop_reason": loop.stop_reason,
                "usage": loop.usage.to_dict(), "calls": loop.calls, "events": loop.events,
                "campaign": campaign, "workspace": str(root)}

    def system_prompt(self, campaign: bool = False) -> str:
        text = self.prompt
        if campaign:
            text += ("\nThis workspace already holds skills/ and memory/ from earlier sessions; "
                     "read them before starting and build on them.")
        return text

    def _task_text(self, workspace: Any) -> str:
        read_task = getattr(workspace, "read_task", None)
        if callable(read_task):
            text = read_task()
            if text:
                return text
        return "Work in the workspace; read TASK.md if present."

    def _max_calls(self, limits: Any) -> int | None:
        limit = getattr(limits, "max_policy_calls", None)
        if self.config.max_steps is None:
            return limit
        return self.config.max_steps if limit is None else min(limit, self.config.max_steps)

    def _workspace_root(self, workspace: Any) -> Path:
        if workspace is None:
            import tempfile
            return Path(tempfile.mkdtemp(prefix="hiagent-roboharness-"))
        return Path(getattr(workspace, "root", workspace))


def build(backend: Backend, prompt: str | None = None, config: Mapping[str, Any] | None = None,
          tools: Sequence[Any] = (), agent_id: str = "roboharness",
          spawn_runner: Any = None) -> RoboharnessAgent:
    """Construct a :class:`RoboharnessAgent`. ``tools`` is accepted for a uniform builder signature;
    extra host tools are passed to :meth:`RoboharnessAgent.run_episode` by the runner, not bound here.
    """
    del tools
    return RoboharnessAgent(backend, prompt=prompt,
                            config=RoboharnessConfig.from_mapping(config or {}),
                            agent_id=agent_id, spawn_runner=spawn_runner)


__all__ = ("RoboharnessAgent", "RoboharnessConfig", "build")
