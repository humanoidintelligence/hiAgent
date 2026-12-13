"""Claude over the Anthropic Messages API.

Adapted from starRoboEval ``AgentPolicies/claude_opus/tools/messages_runtime.py`` (MIT,
StarVLA Team): one conversation per session, the full message list resent on every request,
strict tools, adaptive thinking, server-side context editing and prompt caching. The SDK is
imported lazily (``pip install 'hiagent[claude]'``); credentials come from the environment, never
written anywhere — ``ANTHROPIC_API_KEY``, or ``ANTHROPIC_AUTH_TOKEN`` (+ optional
``ANTHROPIC_BASE_URL``) for a gateway. The SDK reads all three itself.

A gateway may not honour everything the native API does. Two knobs cope: ``tool_result_images``
``"after"`` resends images a tool returned as plain content right after the tool_result (some
gateways drop images inside a tool_result), and a reply that carries several tool calls at once is
reduced to the first, the rest answered as not executed (``disable_parallel_tool_use`` is always
requested, but a gateway may ignore it).

Recovery, as in the reference: connection errors, timeouts and 5xx are retried up to
``network_continuations`` times in a row, ``network_backoff_s`` apart; 429/529 up to
``overload_max_attempts`` times, ``overload_backoff_s`` apart. A refusal raises a policy error;
other unrecoverable errors raise infrastructure errors.
"""
from __future__ import annotations

import base64
import os
import threading
from collections.abc import Mapping, Sequence
from typing import Any

from hiagent.backends.model.base import (
    Backend,
    Image,
    Part,
    Session,
    Text,
    ToolBatch,
    ToolDef,
    Turn,
)
from hiagent.types import AgentError, Usage

CONTEXT_MANAGEMENT_BETA = "context-management-2025-06-27"
TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens",
                "cache_creation_input_tokens")

DEFAULTS: dict[str, Any] = {
    "model": "claude-opus-5-5",
    "effort": "medium",
    "thinking": "adaptive",
    "max_tokens": 32000,
    "timeout_s": 900,
    # Gateway fallbacks (no effect on the native API, which supports both natively):
    #   tool_result_images: "in" keeps images inside the tool_result (native default); "after"
    #     resends them as a user message right after it, for a gateway that drops images in a
    #     tool_result (api123: "the upstream protocol doesn't support images in tool results").
    "tool_result_images": "in",
    "context_editing": "clear_tool_uses_20250919",
    "context_trigger_input_tokens": 80000,
    "context_keep_tool_uses": 8,
    "context_clear_at_least_input_tokens": 30000,
    "context_clear_tool_inputs": False,
    "network_continuations": 20,
    "network_backoff_s": 10,
    "overload_max_attempts": 10,
    "overload_backoff_s": 30,
    "extra_headers": {},      # default_headers passed to the anthropic SDK (e.g. a gateway header).
    "episode_header": "X-Episode-Id",  # per-request header carrying the episode id (see
                              # Backend.set_episode); None to send no episode header.
}


def _field(block: Any, name: str) -> Any:
    return block.get(name) if isinstance(block, dict) else getattr(block, name, None)


def _block(part: Part) -> dict[str, Any]:
    if isinstance(part, Text):
        return {"type": "text", "text": part.text}
    if isinstance(part, Image):
        return {"type": "image", "source": {
            "type": "base64", "media_type": part.media_type,
            "data": base64.b64encode(part.data).decode()}}
    raise TypeError(f"unsupported content part {type(part).__name__}")


def _content(parts: Sequence[Part]) -> list[dict[str, Any]]:
    return [_block(part) for part in parts]


def classify_error(error: BaseException) -> str | None:
    """``"overload"`` or ``"network"`` for an error a retry may recover; ``None`` otherwise."""
    try:
        import anthropic
        import httpx
    except ImportError:  # pragma: no cover - only without the SDK
        return None
    if isinstance(error, (anthropic.APIConnectionError, httpx.TransportError)):
        return "network"
    if isinstance(error, anthropic.APIStatusError):
        status = getattr(error, "status_code", None)
        body = getattr(error, "body", None)
        kind = body.get("error", {}).get("type") if isinstance(body, dict) else None
        if status in (429, 529) or kind in ("rate_limit_error", "overloaded_error"):
            return "overload"
        if status == 408 or (isinstance(status, int) and status >= 500) or kind == "api_error":
            return "network"
    return None


class ClaudeSession(Session):
    def __init__(self, backend: ClaudeBackend, system: str, tools: Sequence[ToolDef]) -> None:
        self.backend = backend
        self.config = backend.config
        self.settings = backend.request_settings(system, tools)
        self.messages: list[dict[str, Any]] = []
        self.pending: str | None = None
        self.batch = ToolBatch()  # serializes a turn that returned several tool_use blocks
        self._results: list[dict[str, Any]] = []  # tool_results of the current batch, flushed together
        self._moved: list[Image] = []  # images pulled from tool_results (tool_result_images="after")
        self.reported_model: str | None = None
        self.context_edits: list[Any] = []
        self.network_streak = 0
        self.overload_streak = 0
        self._closed = threading.Event()

    # Session API

    def begin(self, parts: Sequence[Part]) -> Turn:
        self.messages.append({"role": "user", "content": _content(parts)})
        return self._request()

    def answer(self, call_id: str, parts: Sequence[Part], is_error: bool = False) -> Turn:
        if call_id != self.pending:
            raise AgentError("stale_call", f"no pending call {call_id!r}")
        kept, moved = self._split_result_images(parts)
        result: dict[str, Any] = {"type": "tool_result", "tool_use_id": call_id,
                                  "content": _content(kept)}
        if is_error:
            result["is_error"] = True
        # Anthropic requires every tool_use of one assistant message to be answered in the single
        # user message that follows it, so accumulate the results of a batch and flush them together
        # once the batch is drained — no request goes out mid-batch.
        self._results.append(result)
        self._moved.extend(moved)
        self.batch.mark_executed()
        self.pending = None
        # A failed call stops the rest of the batch; answer the skipped calls as errors (so every
        # tool_use is answered) and flush.
        if is_error:
            self._results.extend(self._skip_stubs(self.batch.skip_rest(
                "prior call in the same turn failed")))
            return self._flush()
        nxt = self.batch.take_next()
        if nxt is not None:
            return self._expose(nxt)
        return self._flush()

    def _flush(self) -> Turn:
        """Send the accumulated tool_results of a drained batch as one user message, then request."""
        content = self._results
        moved = self._moved
        self._results, self._moved = [], []
        self.messages.append({"role": "user", "content": content})
        if moved:  # a gateway dropped images in a tool_result: resend them as plain content
            self.messages.append({"role": "user", "content": [
                {"type": "text", "text": "Images returned by the tools above:"},
                *[_block(im) for im in moved]]})
        return self._request()

    def _expose(self, call: dict[str, Any]) -> Turn:
        """Expose a queued call as the next pending tool call, without a new model request."""
        self.pending = call["id"]
        return Turn(kind="tool_call", call_id=call["id"], name=call["name"], arguments=call["input"])

    def _skip_stubs(self, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Error tool_results for calls left unrun, so every tool_use is answered (the API needs it)
        and the model re-requests them one at a time."""
        return [{"type": "tool_result", "tool_use_id": call["id"], "is_error": True,
                 "content": [{"type": "text", "text": "not executed: the previous tool call ended "
                              "the turn; please request this again on its own"}]}
                for call in calls]

    def _split_result_images(self, parts: Sequence[Part]) -> tuple[list[Part], list[Image]]:
        """With ``tool_result_images="after"``, pull images out of the tool_result to resend them as
        a following user message; otherwise leave them in place (the native API accepts them)."""
        if self.config["tool_result_images"] != "after":
            return list(parts), []
        kept = [p for p in parts if not isinstance(p, Image)]
        moved = [p for p in parts if isinstance(p, Image)]
        if moved and not kept:
            kept = [Text("(see the images in the next message)")]
        return kept, moved

    def nudge(self, parts: Sequence[Part]) -> Turn:
        content = _content(parts)
        last = self.messages[-1] if self.messages else None
        cut = [] if last is None or last["role"] != "assistant" else [
            b for b in last["content"] if _field(b, "type") == "tool_use"]
        if cut:  # a call cut off at max_tokens: answer it as not executed, never run it
            blocks = [{"type": "tool_result", "tool_use_id": _field(b, "id"), "is_error": True,
                       "content": content} for b in cut]
        else:
            blocks = content
        self.pending = None
        self.messages.append({"role": "user", "content": blocks})
        return self._request()

    def tool_stats(self) -> dict[str, int]:
        return self.batch.stats()

    def skip_events(self) -> list[dict[str, Any]]:
        return self.batch.drain_events()

    def cancel_pending_batch(self, reason: str) -> None:
        # The episode ended with calls still queued: answer them so every tool_use is answered, and
        # count them skipped. No request follows; the stubs only matter if the model is resumed.
        skipped = self.batch.skip_rest(reason)
        if skipped:
            self._results.extend(self._skip_stubs(skipped))
            content = self._results
            self._results, self._moved = [], []
            self.messages.append({"role": "user", "content": content})
        self.pending = None

    def close(self) -> None:
        self._closed.set()

    def describe(self) -> dict[str, Any]:
        settings = {k: v for k, v in self.settings.items() if k not in ("system", "tools")}
        return {"backend": "claude", "settings": settings, "reported_model": self.reported_model,
                "tools": [t["name"] for t in self.settings["tools"]],
                "context_edits": self.context_edits}

    # Requests

    def _request(self) -> Turn:
        usage = Usage()
        while True:
            if self._closed.is_set():
                raise AgentError("cancelled", "session closed")
            usage.requests += 1
            try:
                message = self.backend.send({**self.settings, "messages": list(self.messages)})
            except AgentError:
                raise
            except Exception as exc:  # noqa: BLE001 - classified below
                kind = classify_error(exc)
                if kind == "overload" and self.overload_streak < self.config["overload_max_attempts"] - 1:
                    self.overload_streak += 1
                    self._sleep(self.config["overload_backoff_s"])
                    continue
                if kind == "network" and self.network_streak < self.config["network_continuations"]:
                    self.network_streak += 1
                    self._sleep(self.config["network_backoff_s"])
                    continue
                code = {"overload": "overload_attempts_exhausted",
                        "network": "network_continuations_exhausted"}.get(kind or "",
                                                                         "messages_request_failed")
                raise AgentError(code, type(exc).__name__) from None
            return self._turn(message, usage)

    def _sleep(self, seconds: float) -> None:
        if self._closed.wait(seconds):
            raise AgentError("cancelled", "session closed")

    def _turn(self, message: Any, usage: Usage) -> Turn:
        raw = _field(message, "usage")
        for name in TOKEN_FIELDS:
            value = _field(raw, name) if raw is not None else None
            if isinstance(value, int):
                setattr(usage, name, (getattr(usage, name) or 0) + value)
        self.reported_model = _field(message, "model")
        management = _field(message, "context_management")
        applied = _field(management, "applied_edits") if management is not None else None
        if applied:
            self.context_edits.extend(applied)
        content = list(_field(message, "content") or [])
        if content:  # thinking blocks and all go back unchanged
            self.messages.append({"role": "assistant", "content": content})
        stop = _field(message, "stop_reason")
        calls = [b for b in content if _field(b, "type") == "tool_use"]
        text = "".join(_field(b, "text") or "" for b in content if _field(b, "type") == "text")
        if stop == "refusal":
            raise AgentError("model_refusal", "the model declined", category="policy")
        if stop == "tool_use" and calls:
            self.network_streak = self.overload_streak = 0
            # The Session API exposes one call at a time. A reply may hold several tool_use blocks
            # (a gateway may ignore ``disable_parallel_tool_use``); run them in order — expose the
            # first now and queue the rest for the following answer() calls (ToolBatch), each
            # answered with its own tool_result, so the turn pump runs them one by one.
            entries = [{"id": _field(c, "id"), "name": _field(c, "name"),
                        "input": _field(c, "input")} for c in calls]
            first = self.batch.start(entries)
            turn = self._expose(first)
            turn.stop, turn.text, turn.usage = stop, text, usage
            return turn
        if stop in ("end_turn", "stop_sequence", "max_tokens"):
            return Turn(kind="ended", stop=stop, text=text, usage=usage)
        raise AgentError("unexpected_stop_reason", str(stop))


class ClaudeBackend(Backend):
    """Settings: see :data:`DEFAULTS`. ``client`` may inject a fake SDK client for tests."""

    name = "claude"

    def __init__(self, config: Mapping[str, Any]) -> None:
        config = dict(config)
        self._client = config.pop("client", None)
        unknown = set(config) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown claude backend settings: {sorted(unknown)}")
        self.config: dict[str, Any] = {**DEFAULTS, **config}
        self.config["extra_headers"] = dict(self.config["extra_headers"] or {})
        self._lock = threading.Lock()

    @property
    def client(self) -> Any:
        with self._lock:
            if self._client is None:
                import anthropic
                # No credentials passed in: the SDK reads ANTHROPIC_API_KEY, or ANTHROPIC_AUTH_TOKEN
                # (+ ANTHROPIC_BASE_URL) for a gateway, from the environment itself. Passing
                # api_key=None explicitly is fine, but letting the SDK read all three keeps the
                # gateway (AUTH_TOKEN-only) path working.
                headers = self.config["extra_headers"] or None
                self._client = anthropic.Anthropic(max_retries=0, default_headers=headers)
            return self._client

    def request_settings(self, system: str, tools: Sequence[ToolDef]) -> dict[str, Any]:
        """Everything but the messages; identical for every request of a session."""
        c = self.config
        specs = []
        for tool in tools:
            spec: dict[str, Any] = {"name": tool.name, "description": tool.description,
                                    "input_schema": dict(tool.input_schema)}
            if tool.strict:
                spec["strict"] = True
            specs.append(spec)
        return {
            "model": c["model"], "max_tokens": c["max_tokens"],
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "tools": specs,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            "thinking": {"type": c["thinking"]},
            "output_config": {"effort": c["effort"]},
            "cache_control": {"type": "ephemeral"},
            "context_management": {"edits": [{
                "type": c["context_editing"],
                "trigger": {"type": "input_tokens", "value": c["context_trigger_input_tokens"]},
                "keep": {"type": "tool_uses", "value": c["context_keep_tool_uses"]},
                "clear_at_least": {"type": "input_tokens",
                                   "value": c["context_clear_at_least_input_tokens"]},
                "clear_tool_inputs": c["context_clear_tool_inputs"]}]},
            "betas": [CONTEXT_MANAGEMENT_BETA],
        }

    def send(self, params: Mapping[str, Any]) -> Any:
        """One streamed request; returns the final message."""
        episode = self.episode_request_headers(self.config["episode_header"])
        extra = {"extra_headers": episode} if episode else {}
        with self.client.beta.messages.stream(**params, timeout=self.config["timeout_s"],
                                              **extra) as stream:
            for _event in stream:
                pass
            return stream.get_final_message()

    def open(self, system: str, tools: Sequence[ToolDef]) -> ClaudeSession:
        return ClaudeSession(self, system, tools)

    def preflight(self) -> list[str]:
        problems = []
        if self._client is None:
            try:
                import anthropic  # noqa: F401
            except ImportError:
                problems.append("the anthropic SDK is missing: pip install 'hiagent[claude]'")
            if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
                problems.append("neither ANTHROPIC_API_KEY nor ANTHROPIC_AUTH_TOKEN is set")
        return problems

    def count_tokens(self, system: str, tools: Sequence[ToolDef],
                     sample: Sequence[Part]) -> int:
        """Check the request shape with a token count; generates nothing."""
        settings = self.request_settings(system, tools)
        params = {k: settings[k] for k in ("model", "system", "tools", "thinking",
                                           "context_management", "betas")}
        result = self.client.beta.messages.count_tokens(
            **params, messages=[{"role": "user", "content": _content(sample)}])
        return int(_field(result, "input_tokens"))
