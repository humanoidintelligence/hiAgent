"""Run a hiAgent agent on a robot for one instruction (the hibench-free core of benchmarking).

:func:`run_on_robot` drives one of hiAgent's agents on a connected :class:`hirobot.Robot` for one
instruction and returns a :class:`~hiagent.run.RunResult`. It wraps the robot in-process as the
agent's tools (hiRobot's :class:`~hirobot.mcp.tools.RobotTools`, no MCP server, no subprocess),
builds the agent via :func:`hiagent.agents.build_agent`, and delegates to :func:`hiagent.run.run`
so budgets, cancellation and the result shape stay single-sourced. Each agent's registry entry
says how it takes the tools (:attr:`~hiagent.agents.AgentSpec.tools_via`): the tool-call agents
(``rpent``, ``openeta``, ``uni_robot_agent``, …) get the robot tools as ``tools=``; the cell and
shell agents (``cap_x`` and the ``pyrua_lean`` → ``hexashell`` → ``fast_rua`` lineage, …) get an
:class:`~hiagent.tools.mcp_bridge.McpBridge` over the same tools. Before the model runs, the
served tool names are checked against the agent's declared
:attr:`~hiagent.agents.AgentSpec.tools`, so a missing tool raises ``ValueError`` up front. The
agent never gets ``reset``: that is the caller's (the episode protocol's).

This module has **no** ``import hibench``: the hiBench policy that scores a run (``HiAgentPolicy``)
is glue kept out of the package, in ``examples/benchmark/hibench_policy.py``, loaded by hiBench's
``--policy path:Class``. It reuses :func:`run_on_robot` and :func:`_robot_done` from here. So
``import hiagent`` (and this module) needs neither hibench nor — at module load — ``anthropic`` or
the ``mcp`` client (``create_backend`` and ``connect_mcp`` are reached lazily inside
``hiagent.serve``). ``hirobot`` is imported lazily inside the functions that need it.

When the evaluator ends an episode it refuses further commands; ``RobotTools`` turns that refusal
into a tool error the agent sees (a failed ``send_actions`` result, or a ``ToolError`` on another
command), so the agent keeps running on its own budget. :func:`run_on_robot` reads the end from the
robot's ``done`` state afterwards and reports ``stop_reason="episode_over"`` (distinct from
``"cancelled"``, an outside cancel, and ``"budget_exhausted"``, the agent's own budget).
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from hiagent.backends.model.base import Image, Part, Text, ToolDef
from hiagent.run import Limits, RunHandle, RunResult
from hiagent.serve import AGENT_TOOL_CATEGORIES, build_and_run
from hiagent.tools.base import HostTool
from hiagent.types import Observation


class _RobotToolsHostTool(HostTool):
    """One hiRobot MCP tool, called in-process through a shared :class:`RobotTools`.

    Turns the tool's :class:`~hirobot.mcp.tools.ToolSpec` into the :class:`ToolDef` the model sees and
    each :class:`~hirobot.mcp.tools.ToolResult` into the ``(parts, failed)`` the tool loop expects,
    the same mapping :func:`hiagent.tools.mcp.result_parts` makes for a real MCP result: JSON-able
    ``data`` becomes a :class:`Text`, images become :class:`Image` parts, a non-``OK`` code is a
    failure. When a referee (a hiBench ``Evaluator``) has ended the episode it refuses further
    commands; ``RobotTools`` turns that refusal into a failed result (``send_actions``) or a
    ``ToolError`` (other commands), so it reaches the agent as a tool error, not an exception. The
    episode-over verdict is read from the robot afterwards (see :func:`run_on_robot`), not from here.
    """

    def __init__(self, tools: Any, spec: Any) -> None:
        self._tools = tools
        self._name = spec.name
        self.definition = ToolDef(name=spec.name, description=spec.description,
                                  input_schema=dict(spec.schema))

    def call(self, arguments: Any, observation: Observation) -> tuple[list[Part], bool]:
        from hirobot.mcp.tools import ToolError

        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                return [Text(f"{self._name}: arguments are not valid JSON")], True
        if not isinstance(arguments, Mapping):
            return [Text(f"{self._name}: arguments must be an object")], True
        try:
            result = self._tools.call(self._name, dict(arguments))
        except ToolError as exc:
            return [Text(f"{self._name}: {exc} [{exc.code}]")], True
        return self._result_parts(result)

    def _result_parts(self, result: Any) -> tuple[list[Part], bool]:
        parts: list[Part] = []
        data = dict(result.data)
        if result.frames:
            data["frames"] = dict(result.frames)
        if result.arrays:
            data["arrays"] = [{"uri": a.uri, "name": a.name, "meta": a.meta} for a in result.arrays]
        parts.append(Text(json.dumps(data, default=str)))
        for img in result.images:
            parts.append(Image(img.jpeg, "image/jpeg"))
        if not result.ok and result.message:
            parts.append(Text(f"[{result.code}] {result.message}"))
        return parts, not result.ok


def _camera_names(robot: Any) -> list[str]:
    try:
        return [c.name for c in robot.embodiment.cameras]
    except Exception:  # noqa: BLE001 - cameras are optional; fall back to positional image keys
        return []


def _robot_tools(robot: Any, categories: Sequence[str]) -> tuple[Any, list[HostTool]]:
    """Wrap a connected robot as host tools for the agent, in-process (no MCP server)."""
    from hirobot.mcp.config import McpSettings
    from hirobot.mcp.tools import RobotTools

    tools = RobotTools(robot, McpSettings(tools=tuple(categories)))
    host = [_RobotToolsHostTool(tools, spec) for spec in tools.specs]
    return tools, host


def run_on_robot(robot: Any, instruction: str, *, config: Mapping[str, Any],
                 limits: Limits | None = None, handle: RunHandle | None = None) -> RunResult:
    """Drive a hiAgent agent on a connected robot for one instruction.

    Args:
        robot: A connected :class:`hirobot.Robot` (usually a hiBench ``Evaluator``). Its ``reset`` is
            not served to the agent; the caller owns the episode protocol.
        instruction: The task text for the agent.
        config: At least ``agent`` (a registry name). Optional: ``backend`` (default ``"claude"``),
            ``prompt``, ``settings`` (agent settings mapping), ``cameras`` (else read from the robot),
            ``categories`` (tool categories, default :data:`AGENT_TOOL_CATEGORIES`).
        limits: Budgets, passed through to :func:`hiagent.run.run`.
        handle: A :class:`RunHandle` for cross-thread cancel.

    Returns:
        The :class:`RunResult`; ``stop_reason`` is ``"episode_over"`` when a referee ended the episode.

    Raises:
        ValueError: The agent is unknown, or it needs a tool the robot's served categories do not
            provide (see :func:`hiagent.agents.check_tools`). Raised before the model runs.
    """
    categories = config.get("categories", AGENT_TOOL_CATEGORIES)
    robot_tools, host = _robot_tools(robot, categories)
    cameras = list(config.get("cameras") or _camera_names(robot))
    # build_and_run (hiagent.serve) is the shared agent-driving core: it checks the tool names, builds
    # the backend/agent, and runs to the end. The only difference from the remote serve path is where
    # ``host`` comes from — here a local RobotTools (no MCP server), there connect_mcp(mcp_url).
    try:
        result = build_and_run(host, instruction, config={**config, "episode_id":
                               config.get("episode_id", "run_on_robot")}, cameras=cameras,
                               limits=limits, handle=handle)
    finally:
        robot_tools.close()
    # A referee ends the episode by refusing commands, which the agent sees as tool errors; the end
    # itself shows in the robot's own done state, and the robot being done is the dominant fact (no
    # further command can do anything), so it outranks the agent's own budget. Two reasons still win:
    # an explicit finish (the agent's honest verdict, which the plan keeps even past the end) and an
    # outside cancel (a deliberate stop from the caller).
    if _robot_done(robot) and result.stop_reason not in ("finished", "cancelled"):
        return replace(result, stop_reason="episode_over")
    return result


def _robot_done(robot: Any) -> bool:
    try:
        return bool(robot.done)
    except Exception:  # noqa: BLE001 - a plain robot (not an evaluator) has no episode notion
        return False


__all__ = ("run_on_robot",)
