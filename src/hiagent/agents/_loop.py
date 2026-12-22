"""The shared turn pump for the code-driven agents (``code_writes``, ``shell_runs``).

Every agent is a plain tool-call loop: the model calls a tool (an MCP robot/perception tool for
``tool_calls``/``rpent``, ``python`` for a cell, ``shell``/``read_file``/... for a workspace), reads
the result, and calls again until it calls ``finish`` or a budget runs out. That pump is the same
across agents, so it lives here once. The caller (an agent's ``run_episode``) opens the backend
session and supplies the host tools; this module answers each tool call, routes it to the tool, and
stops on ``finish``, cancellation, or budget.

It never produces action vectors; an agent reaches the robot through the tools it was given (an MCP
``send_actions``, a cell's ``robot`` proxy, a shell script's client import), not through this loop.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hiagent.backends.model.base import Part, Session, Text
from hiagent.tools.base import HostTool
from hiagent.types import Observation, Usage

#: Default name of the terminal tool: calling it ends the loop with ``stop_reason="finished"``.
FINISH = "finish"
#: Sent after the model ends a turn without calling a tool, to ask it to act or finish.
NUDGE = ("End your turn only by calling a tool. Call one of the available tools to act, or "
         "finish when the task is done.")


@dataclass
class LoopResult:
    """What :func:`run_tool_loop` produced.

    Attributes:
        answer: The ``finish`` summary, or "" if the loop stopped for another reason.
        stop_reason: ``"finished"``, ``"budget_exhausted"``, ``"cancelled"`` or ``"no_finish"``
            (the session ended without a ``finish`` call).
        usage: Tokens and requests spent across every turn.
        calls: How many tool calls the model made (``finish`` included).
        nudges: How many turns ended without a tool call and were answered with :data:`NUDGE`.
        events: One entry per tool call (name, whether it errored) and per skipped call (name, why).
        tool_stats: How the backend handled turns with several tool calls
            (``multi_tool_turns``/``tool_calls_executed``/``tool_calls_skipped``); see
            :meth:`~hiagent.backends.model.base.Session.tool_stats`.
    """

    answer: str
    stop_reason: str
    usage: Usage
    calls: int = 0
    nudges: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    tool_stats: dict[str, int] = field(default_factory=dict)


class _Budget:
    """The per-loop stop conditions, checked between tool calls."""

    def __init__(self, cancel: Any, max_calls: int | None, started: float, wall_clock_s: float | None,
                 clock: Any) -> None:
        self._cancel = cancel
        self._max_calls = max_calls
        self._started = started
        self._wall = wall_clock_s
        self._clock = clock

    def stop_reason(self, calls: int) -> str | None:
        if self._cancel is not None and getattr(self._cancel, "cancelled", False):
            return "cancelled"
        if self._max_calls is not None and calls >= self._max_calls:
            return "budget_exhausted"
        if self._wall is not None and self._clock() - self._started >= self._wall:
            return "budget_exhausted"
        return None


def run_tool_loop(session: Session, tools: Mapping[str, HostTool], initial: Sequence[Part], *,
                  observation: Observation, cancel: Any = None, max_calls: int | None = None,
                  wall_clock_s: float | None = None, finish_name: str = FINISH,
                  clock: Any = None) -> LoopResult:
    """Drive ``session`` through tool calls until finish, budget or cancellation.

    Args:
        session: An open backend session (the agent opened it with its tools and system prompt).
        tools: Tool name to :class:`~hiagent.tools.base.HostTool`. Must include ``finish_name``.
        initial: The first user content (the task statement and any starting context).
        observation: Passed to every ``HostTool.call``; code tools ignore it, but ``finish`` and
            perception tools read it. Code agents pass the bridge's initial observation.
        cancel: An object with a ``cancelled`` property, checked between calls; ``None`` disables.
        max_calls: Most model rounds allowed before stopping with ``"budget_exhausted"``: each tool
            call counts, and so does each turn that ended without one and was nudged, so a model
            that keeps answering in text cannot run past the budget.
        wall_clock_s: Wall-clock budget in seconds, or ``None``.
        finish_name: The terminal tool's name.
        clock: Monotonic clock, injectable for tests; defaults to :func:`time.monotonic`.

    Returns:
        A :class:`LoopResult`. The session is left open; the caller closes it in ``end``.
    """
    import time

    clock = clock or time.monotonic
    if finish_name not in tools:
        raise ValueError(f"the tool loop needs a {finish_name!r} tool; got {sorted(tools)}")
    usage = Usage()
    events: list[dict[str, Any]] = []
    calls = 0
    nudges = 0
    answer = ""
    budget = _Budget(cancel, max_calls, clock(), wall_clock_s, clock)

    def _finish(answer: str, stop: str) -> LoopResult:
        """Build the result, logging any tool calls the backend left unrun because we stopped.

        Stopping (finish, budget or cancel) can leave a multi-call turn's later calls queued; they
        were not executed, so count them skipped and note why.
        """
        reason = "episode finished before this call ran" if stop == "finished" else stop
        session.cancel_pending_batch(reason)  # count/queue the batch's unrun calls, if any
        events.extend(session.skip_events())
        return LoopResult(answer, stop, usage, calls, nudges, events, session.tool_stats())

    turn = session.begin(list(initial))
    while True:
        usage.add(turn.usage)
        stop = budget.stop_reason(calls + nudges)
        if stop is not None:
            return _finish(answer, stop)
        if turn.kind == "ended":
            nudges += 1
            turn = session.nudge([Text(NUDGE)])
            continue
        name = turn.name or ""
        tool = tools.get(name)
        if tool is None:
            result: list[Part] = [Text(f"no such tool {name!r}; available: {sorted(tools)}")]
            failed = True
        else:
            result, failed = tool.call(turn.arguments, observation)
        calls += 1
        events.append({"event": "tool_call", "tool": name, "is_error": failed})
        if name == finish_name and not failed:
            # Stop without answering: finish ends the episode, so there is no next turn to pay for.
            # The caller closes the session.
            return _finish(_finish_summary(turn.arguments), "finished")
        turn = session.answer(turn.call_id, result, is_error=failed)
        events.extend(session.skip_events())  # a failed call may have skipped the rest of a batch


def _finish_summary(arguments: Any) -> str:
    """The public answer text from a ``finish`` call's arguments."""
    if isinstance(arguments, Mapping):
        summary = arguments.get("summary")
        if isinstance(summary, str):
            return summary
    return ""


__all__ = ("FINISH", "LoopResult", "run_tool_loop")
