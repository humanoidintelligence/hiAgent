"""The one entry point: ``run`` one task to the end and return a :class:`RunResult`.

The harness holds the loop and a workspace. hiAgent drives the model directly through a backend
(``api``, ``claude``, ``codex``, ``echo``): hiAgent owns the loop end to end. Every agent exposes
``run_episode(context,
bridge=None, ...)`` and owns its own tool-call loop: the ``tool_calls`` agent and ``rpent`` drive a
robot over MCP tools (:class:`hiagent.agents.tool_calls.ToolCallsAgent`), and the code-driven agents
(``code_writes``, ``shell_runs``) drive a kernel cell or a shell workspace. ``run`` dispatches to
``run_episode`` and returns a :class:`RunResult`.

Every agent hiAgent hosts is native: it runs in this process on a backend and reaches the robot
and perception through MCP, not as a wrapped subprocess harness. A caller that already has an
episode loop (hiBench's solver) can keep calling ``run_episode`` directly; ``run`` is for the
"give me one task, drive it to the end" case.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hiagent.types import EpisodeContext, Observation, Usage

#: Backends that drive the model in hiAgent's own loop. These are the only backends: every
#: agent is native (DESIGN.md section 9).
OWN_LOOP_BACKENDS = ("api", "claude", "codex", "echo")


@dataclass
class Limits:
    """Budgets for one run. ``None`` means no limit from hiAgent (the caller may still cap)."""

    max_policy_calls: int | None = None
    wall_clock_s: float | None = None


@dataclass
class RunResult:
    """What one :func:`run` produced.

    Attributes:
        answer: The agent's final public summary (its ``finish`` declaration, if any).
        stop_reason: ``"finished"``, ``"budget_exhausted"``, ``"cancelled"``, ``"episode_over"``
            (a referee ended the episode, e.g. under :func:`hiagent.bench.run_on_robot`), or an
            error code.
        usage: Tokens and requests spent.
        latency_s: Wall-clock seconds the run took.
        cost_usd: Estimated cost when the backend reports it, else ``None``.
        steps: How many policy calls were made.
        events: Structured log entries from the agent.
        summary: The agent's ``end_episode`` summary, when there is one.
        tool_stats: How turns with several tool calls were handled
            (``multi_tool_turns``/``tool_calls_executed``/``tool_calls_skipped``); empty when the
            agent does not report it.
        config_hash: A deterministic fingerprint of what produced this run (agent, prompt, tool
            interface, model, hiAgent version); see :mod:`hiagent.runspec`. Empty if not computed.
        run_spec: The identifying fields behind ``config_hash`` (``agent``/``model``/
            ``hiagent_version``/``config_hash``), for hiBench's merge-or-resume decision and
            hiTrain's checkpoint metadata. Empty when ``config_hash`` is empty.
    """

    answer: str
    stop_reason: str
    usage: Usage
    latency_s: float
    cost_usd: float | None = None
    steps: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    tool_stats: dict[str, int] = field(default_factory=dict)
    config_hash: str = ""
    run_spec: dict[str, Any] = field(default_factory=dict)


class _Cancel:
    """A thread-safe cancel flag shared between the caller and the run loop."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


@dataclass
class RunHandle:
    """A running own-loop run that can be cancelled from another thread.

    ``cancel()`` is safe from any thread: it sets the flag the loop checks between policy calls and
    closes the agent's session so an in-flight ``act`` raises promptly.
    """

    _cancel: _Cancel
    _agent: Any

    def cancel(self) -> None:
        self._cancel.cancel()
        close = getattr(self._agent, "close", None)
        if callable(close):
            close()


def new_handle() -> RunHandle:
    """A cancellation handle to pass to :func:`run` and ``cancel()`` from another thread."""
    return RunHandle(_cancel=_Cancel(), _agent=None)


def backend_kind(backend: str) -> str:
    """``"own_loop"`` for a known backend; raises for an unknown one.

    Every backend is own-loop now that agents are native; the function stays so callers and the
    record keep a single vocabulary for "where the loop lives".
    """
    if backend in OWN_LOOP_BACKENDS:
        return "own_loop"
    raise ValueError(f"unknown backend {backend!r}; known: {OWN_LOOP_BACKENDS}")


def run(task: Any, *, agent: Any, backend: str = "echo", tools: Sequence[Any] = (),
        workspace: Any = None, limits: Limits | None = None,
        handle: RunHandle | None = None) -> RunResult:
    """Run one task to the end on an own-loop backend.

    Args:
        task: A :class:`CodeTask` — ``context`` (:class:`~hiagent.types.EpisodeContext`) and a
            ``bridge`` (:class:`Bridge`) for the task text and episode-over check, or ``None`` when
            the robot is reached entirely through MCP tools.
        agent: An episode agent exposing ``run_episode(context, bridge=None, ...)``, e.g. from
            :func:`hiagent.agents.build_agent`.
        backend: The backend name (for recording and dispatch). Must be an own-loop backend here.
        tools: Host tools passed through to the agent's ``run_episode`` (the MCP tools it drives).
        workspace: An optional :class:`hiagent.workspace.Workspace` for logs and persistence.
        limits: Budgets. The agent may stop sooner.
        handle: Pass a :class:`RunHandle` to allow cancellation from another thread.

    Every agent owns its tool-call loop and exposes ``run_episode``; ``run`` validates the backend
    and dispatches to it.
    """
    backend_kind(backend)  # validate; every backend is own-loop now
    limits = limits or Limits()
    cancel = handle._cancel if handle is not None else _Cancel()
    if handle is not None:
        handle._agent = agent

    if not hasattr(agent, "run_episode"):
        raise TypeError(
            f"agent {type(agent).__name__!r} has no run_episode(); every hiAgent agent must "
            "expose it (see hiagent.agents.build_agent)."
        )
    return _run_code_agent(task, agent=agent, backend=backend, tools=tools,
                            workspace=workspace, limits=limits, cancel=cancel)


def _record(workspace: Any, task: Any, stop_reason: str, answer: str, usage: Usage,
            summary: Mapping[str, Any]) -> None:
    episode = getattr(task, "episode_id", None) or "run"
    try:
        workspace.write_result(episode, {"stop_reason": stop_reason, "answer": answer,
                                         "usage": usage.to_dict(), "summary": dict(summary)})
    except (OSError, TypeError, ValueError):  # logging must never fail the run
        pass


def _backend_model(backend_obj: Any) -> str | None:
    """The model id a backend is configured with, if it exposes one (for the run spec)."""
    config = getattr(backend_obj, "config", None)
    if isinstance(config, Mapping):
        model = config.get("model")
        return str(model) if model is not None else None
    return None


def _spec_for(agent: Any, tools: Sequence[Any]) -> dict[str, Any]:
    """Build the run spec (agent, model, hiAgent version, config hash) for ``agent``.

    Reads the agent's name (``agent_id``), prompt, and backend model, plus the tools the model
    saw, and hashes them with :mod:`hiagent.runspec`. Any attribute it cannot read falls back to a
    safe default so a run never fails over spec bookkeeping.
    """
    from hiagent import __version__
    from hiagent.runspec import run_spec

    return run_spec(agent=str(getattr(agent, "agent_id", "") or ""),
                    prompt=getattr(agent, "prompt", None),
                    tools=tools,
                    model=_backend_model(getattr(agent, "backend", None)),
                    version=__version__)


def _run_code_agent(task: Any, *, agent: Any, backend: str, tools: Sequence[Any],
                     workspace: Any, limits: Limits, cancel: _Cancel) -> RunResult:
    """Drive a code-driven agent: it owns its tool-call loop over a :class:`Bridge`."""
    started = time.monotonic()
    bridge: Bridge | None = getattr(task, "bridge", None)
    context: EpisodeContext = task.context
    # Tag the model client with the episode id before the agent opens its session, so a recording
    # proxy in front of the model service can key requests to this episode (see Backend.set_episode).
    backend_obj = getattr(agent, "backend", None)
    if backend_obj is not None and hasattr(backend_obj, "set_episode"):
        backend_obj.set_episode(getattr(task, "episode_id", None))
    spec = _spec_for(agent, tools)
    summary = agent.run_episode(context, bridge, limits=limits, cancel=cancel,
                                 workspace=workspace, tools=tools)
    usage = _usage_from_summary(summary)
    stop_reason = str(summary.get("stop_reason", "finished"))
    answer = str(summary.get("answer", ""))
    events = summary.get("events", [])
    steps = int(summary.get("calls", 0))
    tool_stats = summary.get("tool_stats") or {}
    if workspace is not None:
        _record(workspace, task, stop_reason, answer, usage, summary)
    return RunResult(answer=answer, stop_reason=stop_reason, usage=usage,
                     latency_s=round(time.monotonic() - started, 3), steps=steps,
                     events=events, summary=dict(summary),
                     tool_stats=dict(tool_stats) if isinstance(tool_stats, Mapping) else {},
                     config_hash=str(spec.get("config_hash", "")), run_spec=spec)


def _usage_from_summary(summary: Mapping[str, Any]) -> Usage:
    """Read the ``usage`` dict a code agent returned back into a :class:`Usage`."""
    usage = Usage()
    reported = summary.get("usage")
    if isinstance(reported, Mapping):
        for name in ("requests", "input_tokens", "output_tokens",
                     "cache_read_input_tokens", "cache_creation_input_tokens"):
            if reported.get(name) is not None:
                setattr(usage, name, reported[name])
        usage.complete = bool(reported.get("complete", True))
    return usage


class Bridge:
    """How a code-driven agent reaches the robot and tools, the own-loop analogue of a referee.

    A code agent *calls* robot and tool functions from the Python cell or shell script it writes.
    The caller implements this to connect those calls to the task's world: ``observe`` gives the
    starting context,
    ``call`` runs one named robot/tool function and returns its result, and ``done`` reports whether
    the task's world has ended the episode. hiAgent routes a cell's ``robot`` proxy and a ``shell_runs``
    client call through :meth:`call`; what the name means is the caller's contract.
    """

    def observe(self) -> Observation:
        raise NotImplementedError

    def call(self, name: str, args: Sequence[Any] = (), kwargs: Mapping[str, Any] | None = None) -> Any:
        raise NotImplementedError

    def done(self) -> bool:
        return False


@dataclass
class CodeTask:
    """A unit of work for :func:`run`: an action/observation contract and a :class:`Bridge`."""

    context: EpisodeContext
    bridge: Bridge
    episode_id: str = "run"


__all__ = (
    "OWN_LOOP_BACKENDS",
    "Bridge",
    "CodeTask",
    "Limits",
    "RunHandle",
    "RunResult",
    "backend_kind",
    "new_handle",
    "run",
)
