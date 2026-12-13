"""The backend interface: who runs the model.

A backend opens one :class:`Session` per episode with a system prompt and a tool list. The
agent (``hiagent.agents``) drives the session one turn at a time:

* :meth:`Session.begin` sends the first user content;
* :meth:`Session.answer` answers the model's pending tool call;
* :meth:`Session.nudge` asks again after the model ended a turn without a tool call.

Each returns the model's next :class:`Turn`: one tool call, or the end of its turn. Tools run in
the host (the agent executes them and answers); the backend never executes anything. Transport
recovery (network errors, overload) happens inside the backend; when it gives up it raises
:class:`~hiagent.types.AgentError`.
"""
from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Union

from hiagent.types import Usage


@dataclass(frozen=True)
class Text:
    text: str


@dataclass(frozen=True)
class Image:
    data: bytes
    media_type: str = "image/png"

    def data_uri(self) -> str:
        return f"data:{self.media_type};base64," + base64.b64encode(self.data).decode()


Part = Union[Text, Image]


@dataclass(frozen=True)
class ToolDef:
    """A tool the model may call.

    Attributes:
        name: Tool name.
        description: What the tool does, for the model.
        input_schema: JSON Schema of the arguments.
        strict: Ask the backend to enforce the schema, where it supports that.
    """

    name: str
    description: str
    input_schema: Mapping[str, Any]
    strict: bool = False


@dataclass
class Turn:
    """The model's next move.

    Attributes:
        kind: ``"tool_call"`` or ``"ended"`` (the turn ended without a tool call).
        call_id: Backend id of the call, passed back to :meth:`Session.answer`.
        name: Called tool.
        arguments: Parsed arguments (a dict), or the raw text if it was not valid JSON.
        stop: Backend-specific reason the turn ended (``"end_turn"``, ``"max_tokens"``, ...).
        text: Visible text the model wrote in this turn, if any.
        usage: Tokens and requests spent producing this turn.
    """

    kind: str
    call_id: str | None = None
    name: str | None = None
    arguments: Any = None
    stop: str | None = None
    text: str = ""
    usage: Usage = field(default_factory=Usage)


class Session(ABC):
    """One conversation (one episode)."""

    @abstractmethod
    def begin(self, parts: Sequence[Part]) -> Turn:
        """Send the first user content and return the model's first turn."""

    @abstractmethod
    def answer(self, call_id: str, parts: Sequence[Part], is_error: bool = False) -> Turn:
        """Answer the pending tool call ``call_id`` and return the next turn."""

    @abstractmethod
    def nudge(self, parts: Sequence[Part]) -> Turn:
        """After an ``"ended"`` turn, send more user content and return the next turn.

        A tool call cut off in the ended turn (e.g. at ``max_tokens``) is answered as not
        executed; it is never run.
        """

    def close(self) -> None:
        """Release the conversation; safe to call twice and from another thread."""

    def describe(self) -> dict[str, Any]:
        """Settings as sent and anything the provider reported (model, ids). No secrets."""
        return {}

    def tool_stats(self) -> dict[str, int]:
        """How the session handled turns with several tool calls.

        A model may return several tool calls in one turn; the Session exposes them one at a
        time (:class:`Turn` has a single ``call_id``) and executes them in order, so the turn
        pump stays a plain one-call-at-a-time loop. These counters record that:

        * ``multi_tool_turns`` — turns whose reply held more than one tool call;
        * ``tool_calls_executed`` — calls answered by the host (one per :meth:`answer`);
        * ``tool_calls_skipped`` — calls from a batch left unrun (a prior call errored, or the
          episode ended first), each still answered with an error tool result.

        Default empty: backends that never batch need not override it.
        """
        return {}

    def skip_events(self) -> list[dict[str, Any]]:
        """One entry per skipped tool call (name and why), for the agent's event log.

        Returned once and cleared, so the turn pump can drain them as they accrue. Default empty.
        """
        return []

    def cancel_pending_batch(self, reason: str) -> None:
        """Skip the not-yet-exposed calls of the current batch (the episode ended first).

        Called by the turn pump when it stops (finish or budget) with calls still queued. No
        request is sent afterwards, so the extra tool calls just need counting and a skip event.
        Default no-op.
        """


@dataclass
class ToolBatch:
    """Serializes a model turn that returned several tool calls.

    A model may answer with several tool calls in one turn, but :class:`Turn` exposes one at a
    time, so the host runs them in order. This holds the calls not yet exposed, the counters
    :meth:`Session.tool_stats` reports, and the skip log. The owning Session records each tool
    result as answers arrive and sends the next request only once the batch is drained; on an
    error it skips the rest of the batch, and the turn pump skips any leftover when the episode
    ends. Each queued call is a plain dict the backend fills (``id``/``name``/arguments), so the
    helper stays backend-agnostic.
    """

    multi_tool_turns: int = 0
    executed: int = 0
    skipped: int = 0
    queue: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)

    def start(self, calls: list[dict[str, Any]]) -> dict[str, Any]:
        """Record a fresh batch and return its first call, queuing the rest."""
        if len(calls) > 1:
            self.multi_tool_turns += 1
        self.queue = list(calls[1:])
        return calls[0]

    def take_next(self) -> dict[str, Any] | None:
        """The next queued call to expose, or ``None`` when the batch is drained."""
        return self.queue.pop(0) if self.queue else None

    def mark_executed(self) -> None:
        self.executed += 1

    def skip_rest(self, reason: str) -> list[dict[str, Any]]:
        """Drop and return every still-queued call, logging each as skipped."""
        dropped, self.queue = self.queue, []
        for call in dropped:
            self.skipped += 1
            self.events.append({"event": "tool_skipped", "tool": call.get("name"), "reason": reason})
        return dropped

    def drain_events(self) -> list[dict[str, Any]]:
        out, self.events = self.events, []
        return out

    def stats(self) -> dict[str, int]:
        return {"multi_tool_turns": self.multi_tool_turns,
                "tool_calls_executed": self.executed,
                "tool_calls_skipped": self.skipped}


class Backend(ABC):
    """A model runtime; one instance can open many sessions, one at a time or in parallel."""

    #: Registry name, e.g. ``"claude"``.
    name: str = ""

    #: The current episode id, set by :func:`hiagent.run.run` before the agent drives the backend
    #: (see :meth:`set_episode`). ``None`` until set, and for callers that do not route through
    #: ``run`` (the header is simply not added then).
    _episode_id: str | None = None

    def set_episode(self, episode_id: str | None) -> None:
        """Record the episode id so the backend can tag model requests with it.

        :func:`hiagent.run.run` calls this once per run, before the agent opens its session, so a
        recording proxy in front of the model service (hiTrain's, agent-lightning style) can key a
        request to one episode. Backends that reach a network send the id as a request header (see
        each backend's ``episode_header`` setting); ``echo`` and ``codex`` keep it but send nothing.
        The header name and whether it is sent are the model-backend's business, decided per request,
        so no agent's ``run_episode`` signature changes. The header key is provisional until hiTrain
        confirms the transport (header vs URL path vs metadata).
        """
        self._episode_id = episode_id

    def episode_request_headers(self, header_name: str | None) -> dict[str, str]:
        """``{header_name: episode_id}`` when both are set, else ``{}`` (per-request, not cached)."""
        if header_name and self._episode_id is not None:
            return {header_name: str(self._episode_id)}
        return {}

    @abstractmethod
    def open(self, system: str, tools: Sequence[ToolDef]) -> Session:
        """Open a session with a system prompt and a fixed tool list."""

    def preflight(self) -> list[str]:
        """Local checks (dependencies, credentials, binaries) without model inference.

        Returns problems found; empty means ready.
        """
        return []


def create_backend(name: str, config: Mapping[str, Any]) -> Backend:
    """Build a backend by registry name with its settings."""
    if name == "claude":
        from hiagent.backends.model.claude import ClaudeBackend
        return ClaudeBackend(config)
    if name == "codex":
        from hiagent.backends.model.codex import CodexBackend
        return CodexBackend(config)
    if name == "echo":
        from hiagent.backends.model.echo import EchoBackend
        return EchoBackend(config)
    if name == "api":
        from hiagent.backends.model.api import ApiBackend
        return ApiBackend(config)
    raise ValueError(f"unknown backend {name!r}; known: api, claude, codex, echo")
