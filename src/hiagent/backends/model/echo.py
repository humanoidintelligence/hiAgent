"""A backend for tests and demos: a Python function plays the model.

The function receives the session's transcript so far (a list of ``(role, payload)`` entries)
and returns the next :class:`~hiagent.backends.model.base.Turn`. Nothing leaves the process.
"""
from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any, Callable

from hiagent.backends.model.base import Backend, Part, Session, ToolDef, Turn
from hiagent.types import Usage

Responder = Callable[["EchoSession"], Turn]


class EchoSession(Session):
    """Records everything sent and asks the responder for each turn.

    Attributes:
        system: The system prompt.
        tools: The tool list.
        transcript: ``("user", parts)``, ``("tool_result", (call_id, parts, is_error))``,
            ``("nudge", parts)`` and ``("model", turn)`` entries, in order.
    """

    def __init__(self, system: str, tools: Sequence[ToolDef], responder: Responder) -> None:
        self.system = system
        self.tools = list(tools)
        self.transcript: list[tuple[str, Any]] = []
        self.closed = False
        self._responder = responder
        self._ids = itertools.count(1)
        self._pending: str | None = None

    def new_call(self, name: str, arguments: Any) -> Turn:
        """Helper for responders: a tool call with a fresh id."""
        return Turn(kind="tool_call", call_id=f"call_{next(self._ids)}", name=name,
                    arguments=arguments, stop="tool_use")

    def last_parts(self) -> Sequence[Part]:
        """The most recent content sent to the model."""
        for role, payload in reversed(self.transcript):
            if role in ("user", "nudge"):
                return payload
            if role == "tool_result":
                return payload[1]
        return ()

    def _next(self) -> Turn:
        turn = self._responder(self)
        if turn.usage.requests == 0:
            turn.usage = Usage(requests=1)
        self.transcript.append(("model", turn))
        self._pending = turn.call_id if turn.kind == "tool_call" else None
        return turn

    def begin(self, parts: Sequence[Part]) -> Turn:
        self.transcript.append(("user", list(parts)))
        return self._next()

    def answer(self, call_id: str, parts: Sequence[Part], is_error: bool = False) -> Turn:
        if call_id != self._pending:
            raise ValueError(f"answer for {call_id!r}, but the pending call is {self._pending!r}")
        self.transcript.append(("tool_result", (call_id, list(parts), is_error)))
        return self._next()

    def nudge(self, parts: Sequence[Part]) -> Turn:
        self.transcript.append(("nudge", list(parts)))
        return self._next()

    def close(self) -> None:
        self.closed = True

    def describe(self) -> dict[str, Any]:
        return {"backend": "echo"}


class EchoBackend(Backend):
    """Settings: ``responder`` (required), a function ``EchoSession -> Turn``."""

    name = "echo"

    def __init__(self, config: Mapping[str, Any]) -> None:
        responder = config.get("responder")
        if not callable(responder):
            raise TypeError("the echo backend needs a callable 'responder'")
        self.responder: Responder = responder
        self.sessions: list[EchoSession] = []

    def open(self, system: str, tools: Sequence[ToolDef]) -> EchoSession:
        session = EchoSession(system, tools, self.responder)
        self.sessions.append(session)
        return session
