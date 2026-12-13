"""Host tools: tools the harness provides itself, not from a sibling repo.

The harness adds a few tools that belong to no sibling MCP server:

* ``finish`` — the agent's task-completion declaration; it only records a self-report and never
  awards success (success is the evaluator's call, DESIGN.md section 5).
* ``ask_operator`` — on a real robot, ask a human and wait; in simulation it returns "no operator".
* ``spawn_agent`` — start a sub-agent by calling :func:`hiagent.run.run` again (used by ``shell_runs``).
* ``python`` — the restricted cell used by ``code_writes`` (added in :mod:`hiagent.tools.builtin.python`).

Everything else an agent reaches is an MCP tool (hiRobot, hiTool, hiVLA). A host tool is a
:class:`~hiagent.tools.base.HostTool`: it has a :class:`~hiagent.backends.model.base.ToolDef` and a
``call(arguments, observation)`` that returns result parts and an error flag.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from hiagent.backends.model.base import Part, Text, ToolDef
from hiagent.tools.base import HostTool
from hiagent.types import Observation


class FinishTool(HostTool):
    """Record a task-completion declaration. Does not award success; evaluator decides that."""

    def __init__(self) -> None:
        self.declared: dict[str, Any] | None = None
        self.definition = ToolDef(
            name="finish",
            description=("Declare the task finished. Records a self-report only; it does not award "
                         "success (the evaluator decides). Provide a short summary and outcome."),
            input_schema={
                "type": "object", "additionalProperties": False,
                "required": ["summary"],
                "properties": {
                    "summary": {"type": "string"},
                    "outcome": {"type": "string", "enum": ["success", "failure", "unknown"]},
                }})

    def call(self, arguments: Any, observation: Observation) -> tuple[list[Part], bool]:
        if not isinstance(arguments, Mapping) or "summary" not in arguments:
            return [Text("finish: arguments must include a 'summary'")], True
        self.declared = {"summary": str(arguments["summary"]),
                         "outcome": arguments.get("outcome", "unknown")}
        return [Text("recorded; this does not end the episode or award success")], False


class AskOperatorTool(HostTool):
    """Ask a human operator and wait for a reply. In simulation, returns "no operator"."""

    def __init__(self, responder: Callable[[str], str] | None = None) -> None:
        self._responder = responder
        self.definition = ToolDef(
            name="ask_operator",
            description=("Ask a human operator a question and wait for their reply. In simulation "
                         "or unattended runs there is no operator and this returns so."),
            input_schema={
                "type": "object", "additionalProperties": False, "required": ["question"],
                "properties": {"question": {"type": "string"}}})

    def call(self, arguments: Any, observation: Observation) -> tuple[list[Part], bool]:
        if not isinstance(arguments, Mapping) or "question" not in arguments:
            return [Text("ask_operator: arguments must include a 'question'")], True
        if self._responder is None:
            return [Text("no operator available (unattended run)")], False
        return [Text(self._responder(str(arguments["question"])))], False


class SpawnAgentTool(HostTool):
    """Start a sub-agent (``shell_runs``). The runner supplies the callback that invokes ``run`` again."""

    def __init__(self, runner: Callable[[str, Mapping[str, Any]], str] | None = None) -> None:
        self._runner = runner
        self.definition = ToolDef(
            name="spawn_agent",
            description=("Start a sub-agent to handle a subtask and return its answer. Use for a "
                         "self-contained piece of work that benefits from a fresh context."),
            input_schema={
                "type": "object", "additionalProperties": False, "required": ["task"],
                "properties": {"task": {"type": "string"},
                               "agent": {"type": "string"}}})

    def call(self, arguments: Any, observation: Observation) -> tuple[list[Part], bool]:
        if not isinstance(arguments, Mapping) or "task" not in arguments:
            return [Text("spawn_agent: arguments must include a 'task'")], True
        if self._runner is None:
            return [Text("spawn_agent is not available in this configuration")], True
        options = {k: v for k, v in arguments.items() if k != "task"}
        return [Text(self._runner(str(arguments["task"]), options))], False


__all__ = ("AskOperatorTool", "FinishTool", "SpawnAgentTool")
