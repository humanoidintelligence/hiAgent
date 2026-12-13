"""Any OpenAI-compatible chat-completions endpoint (``backend="api"``).

The same class reaches OpenAI itself, a cloud service exposing the OpenAI shape
(DashScope / Model Studio 百炼 for Qwen), or a VLM you serve on vLLM / sglang: a
cloud brain and a self-served brain differ only in ``base_url`` and the key. One
conversation per session, the full message list resent on every request; tools go
in ``tools`` and come back as ``tool_calls``; images go in ``image_url`` parts as
base64 data URLs, so a vision model (e.g. ``qwen3-vl-plus``) sees what a tool returned.

``httpx`` is imported lazily (``pip install 'hiagent[openai]'``). The only credential
is read from the environment variable named by ``api_key_env`` (default
``OPENAI_API_KEY``), never written to ``describe()`` or logs. The endpoint likewise
comes from ``base_url_env`` when that is set (a per-workspace URL kept out of the
config), otherwise from ``base_url``.

Recovery mirrors the Claude backend: connection errors, timeouts, 408 and 5xx are
retried up to ``network_continuations`` times, ``network_backoff_s`` apart; 429 up to
``overload_max_attempts`` times, ``overload_backoff_s`` apart. Other 4xx raise.
"""
from __future__ import annotations

import json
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

DEFAULTS: dict[str, Any] = {
    "model": "gpt-4o-mini",
    "base_url": "https://api.openai.com/v1",
    "base_url_env": None,     # if set, the env var to read base_url from; overrides base_url
    "api_key_env": "OPENAI_API_KEY",
    "api_key": None,          # explicit key overrides the environment variable
    "extra_body": {},         # merged into every request body (e.g. {"enable_thinking": False})
    "extra_headers": {},      # added to every request (e.g. a gateway tenant header). Set after
                              # Authorization, so a key here could override it; never logged.
    "episode_header": "X-Episode-Id",  # request header carrying the episode id (see
                              # Backend.set_episode); None to send no episode header.
    "max_images_kept": None,  # if a positive int, resend only the most recent N tool images (older
                              # ones become a text placeholder) to cap long-episode prompt cost;
                              # None = keep every image (default, unchanged behaviour)
    "temperature": 0.0,
    "top_p": None,
    "max_tokens": None,
    "timeout_s": 120,
    "network_continuations": 20,
    "network_backoff_s": 10,
    "overload_max_attempts": 10,
    "overload_backoff_s": 30,
}


def _text(parts: Sequence[Part]) -> str:
    return "".join(p.text for p in parts if isinstance(p, Text))


def _images(parts: Sequence[Part]) -> list[Image]:
    return [p for p in parts if isinstance(p, Image)]


def _user_content(parts: Sequence[Part]) -> Any:
    """OpenAI ``content`` for a user message: a bare string if text-only, else a parts list."""
    images = _images(parts)
    text = _text(parts)
    if not images:
        return text
    content: list[dict[str, Any]] = []
    if text:
        content.append({"type": "text", "text": text})
    for image in images:
        content.append({"type": "image_url", "image_url": {"url": image.data_uri()}})
    return content


#: Placeholder left where an older image was dropped by ``max_images_kept``.
_IMAGE_OMITTED = "[earlier image omitted]"


def _cap_images(messages: Sequence[dict[str, Any]], keep: int) -> list[dict[str, Any]]:
    """A copy of ``messages`` keeping only the most recent ``keep`` ``image_url`` parts.

    Every camera frame a tool returned stays in history, so a long episode's prompt grows without
    bound. When ``keep`` is a positive int, older image parts are replaced by a short text
    placeholder (so the message still says something and its content list never goes empty) while
    the ``keep`` most recent images are sent intact. History itself is untouched; only the copy sent
    to the model is trimmed. A message whose content is a bare string has no images and is copied
    as-is.
    """
    # Count total images first so we know how many of the earliest to drop.
    total = sum(1 for m in messages for p in _image_parts(m))
    to_drop = total - keep
    if to_drop <= 0:
        return [dict(m) for m in messages]
    dropped = 0
    out: list[dict[str, Any]] = []
    for m in messages:
        parts = _image_parts(m)
        if not parts:
            out.append(dict(m))
            continue
        new_content = []
        for part in m["content"]:
            if part.get("type") == "image_url" and dropped < to_drop:
                new_content.append({"type": "text", "text": _IMAGE_OMITTED})
                dropped += 1
            else:
                new_content.append(part)
        out.append({**m, "content": new_content})
    return out


def _image_parts(message: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The ``image_url`` parts of a message, or ``[]`` if its content is a string or has none."""
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [p for p in content if isinstance(p, Mapping) and p.get("type") == "image_url"]


def classify_error(error: BaseException) -> str | None:
    """``"overload"`` or ``"network"`` for an error a retry may recover; ``None`` otherwise."""
    try:
        import httpx
    except ImportError:  # pragma: no cover - only without httpx
        return None
    if isinstance(error, httpx.TimeoutException):
        return "network"
    if isinstance(error, httpx.TransportError):
        return "network"
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        if status == 429:
            return "overload"
        if status == 408 or status >= 500:
            return "network"
    return None


def _server_detail(error: Any) -> str:
    """What the server said, appended to an HTTP error: a bare 400 names no cause."""
    try:
        import httpx
    except ImportError:  # pragma: no cover
        return ""
    if isinstance(error, httpx.HTTPStatusError):
        body = (error.response.text or "").strip()
        if body:
            return f" | server said: {body[:500]}"
    return ""


class ApiSession(Session):
    def __init__(self, backend: ApiBackend, system: str, tools: Sequence[ToolDef]) -> None:
        self.backend = backend
        self.config = backend.config
        self.settings = backend.request_settings(tools)
        self.system = system
        self.messages: list[dict[str, Any]] = []
        if system:
            self.messages.append({"role": "system", "content": system})
        self.pending: str | None = None
        self.batch = ToolBatch()  # serializes a turn that returned several tool_calls
        self.reported_model: str | None = None
        self.network_streak = 0
        self.overload_streak = 0
        self._closed = threading.Event()

    # Session API

    def begin(self, parts: Sequence[Part]) -> Turn:
        self.messages.append({"role": "user", "content": _user_content(parts)})
        return self._request()

    def answer(self, call_id: str, parts: Sequence[Part], is_error: bool = False) -> Turn:
        if call_id != self.pending:
            raise AgentError("stale_call", f"no pending call {call_id!r}")
        text = _text(parts)
        if is_error:
            text = ("[tool error] " + text).strip()
        # A ``tool`` message carries only text; images a tool returned follow as a user message.
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": text or "(no output)"})
        images = _images(parts)
        if images:
            self.messages.append({"role": "user", "content": _user_content(
                [Text("[images returned by the tool above]"), *images])})
        self.batch.mark_executed()
        self.pending = None
        # A failed call stops the rest of the batch: the model should see the error before issuing
        # more. Answer the skipped calls so every tool_call_id in the assistant message has a reply
        # (OpenAI 400s otherwise), then send the request.
        if is_error:
            self._reject(self.batch.skip_rest("prior call in the same turn failed"))
            return self._request()
        # Otherwise run the next queued call of this turn before going back to the model.
        nxt = self.batch.take_next()
        if nxt is not None:
            return self._expose(nxt)
        return self._request()

    def _reject(self, calls: list[dict[str, Any]]) -> None:
        """Answer each not-executed call so its tool_call_id has a matching ``tool`` message."""
        for call in calls:
            self.messages.append({"role": "tool", "tool_call_id": call["id"],
                                  "content": "not executed: the previous tool call ended the turn"})

    def _expose(self, call: dict[str, Any]) -> Turn:
        """Expose a queued call as the next pending tool call, without a new model request."""
        self.pending = call["id"]
        raw_args = call["raw_args"]
        try:
            arguments: Any = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
        except (ValueError, TypeError):
            arguments = raw_args  # keep the raw text when it is not valid JSON (per Turn's contract)
        return Turn(kind="tool_call", call_id=call["id"], name=call["name"], arguments=arguments)

    def nudge(self, parts: Sequence[Part]) -> Turn:
        # The prior turn ended without an honored tool call, so nothing is dangling: just ask again.
        self.pending = None
        self.messages.append({"role": "user", "content": _user_content(parts)})
        return self._request()

    def tool_stats(self) -> dict[str, int]:
        return self.batch.stats()

    def skip_events(self) -> list[dict[str, Any]]:
        return self.batch.drain_events()

    def cancel_pending_batch(self, reason: str) -> None:
        # The episode ended with calls still queued: answer them so no tool_call_id dangles, and
        # count them skipped. No request follows, so the stubs only matter if the model is resumed.
        self._reject(self.batch.skip_rest(reason))
        self.pending = None

    def close(self) -> None:
        self._closed.set()

    def describe(self) -> dict[str, Any]:
        settings = {k: v for k, v in self.settings.items() if k != "tools"}
        return {"backend": "api", "model": self.config["model"], "base_url": self.backend._base_url(),
                "settings": settings, "reported_model": self.reported_model,
                "tools": [t["function"]["name"] for t in self.settings.get("tools", [])]}

    # Requests

    def _messages_to_send(self) -> list[dict[str, Any]]:
        """The message list for a request: a copy, with old images capped if ``max_images_kept`` set."""
        keep = self.config["max_images_kept"]
        if isinstance(keep, int) and not isinstance(keep, bool) and keep >= 0:
            return _cap_images(self.messages, keep)
        return list(self.messages)

    def _request(self) -> Turn:
        usage = Usage()
        while True:
            if self._closed.is_set():
                raise AgentError("cancelled", "session closed")
            usage.requests += 1
            try:
                data = self.backend.send({**self.settings, "messages": self._messages_to_send()})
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
                        "network": "network_continuations_exhausted"}.get(
                            kind or "", "chat_completions_request_failed")
                raise AgentError(code, type(exc).__name__ + _server_detail(exc)) from None
            return self._turn(data, usage)

    def _sleep(self, seconds: float) -> None:
        if self._closed.wait(seconds):
            raise AgentError("cancelled", "session closed")

    def _turn(self, data: Mapping[str, Any], usage: Usage) -> Turn:
        raw = data.get("usage") or {}
        prompt = raw.get("prompt_tokens")
        completion = raw.get("completion_tokens")
        if isinstance(prompt, int):
            usage.input_tokens = (usage.input_tokens or 0) + prompt
        if isinstance(completion, int):
            usage.output_tokens = (usage.output_tokens or 0) + completion
        cached = (raw.get("prompt_tokens_details") or {}).get("cached_tokens")
        if isinstance(cached, int):
            usage.cache_read_input_tokens = (usage.cache_read_input_tokens or 0) + cached
        self.reported_model = data.get("model")

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        finish = choice.get("finish_reason")
        text = message.get("content") or ""
        calls = message.get("tool_calls") or []

        # A tool call is honored only when the turn was not truncated (max tokens), matching Claude:
        # a call cut off at the token limit is treated as not made.
        if calls and finish != "length":
            self.network_streak = self.overload_streak = 0
            # The model may emit several tool_calls at once, but Session exposes one pending call at
            # a time. Record every tool_call in the assistant message (OpenAI needs a role:"tool"
            # reply for each tool_call_id), then run them in order: expose the first now and queue
            # the rest for the following answer() calls (ToolBatch), so the turn pump runs them one
            # by one without a request in between.
            entries = []
            for i, call in enumerate(calls):
                fn = call.get("function") or {}
                cid = call.get("id") or f"call_{i}"
                raw_args = fn.get("arguments")
                entries.append({"id": cid, "name": fn.get("name", ""), "raw_args": raw_args})
            self.messages.append({"role": "assistant", "content": text or None, "tool_calls": [
                {"id": e["id"], "type": "function",
                 "function": {"name": e["name"], "arguments": e["raw_args"] if isinstance(
                     e["raw_args"], str) else json.dumps(e["raw_args"] or {})}} for e in entries]})
            first = self.batch.start(entries)
            turn = self._expose(first)
            # Carry this turn's stop/text/usage; _expose builds a bare continuation turn otherwise.
            turn.stop, turn.text, turn.usage = finish, text, usage
            return turn

        # Ended turn: null content is only valid beside tool calls, so send "" when there are none.
        self.messages.append({"role": "assistant", "content": text or ""})
        return Turn(kind="ended", stop=finish, text=text, usage=usage)


class ApiBackend(Backend):
    """Settings: see :data:`DEFAULTS`. ``client`` may inject a fake httpx client for tests."""

    name = "api"

    def __init__(self, config: Mapping[str, Any]) -> None:
        config = dict(config)
        self._client = config.pop("client", None)
        unknown = set(config) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown api backend settings: {sorted(unknown)}")
        self.config: dict[str, Any] = {**DEFAULTS, **config}
        self.config["extra_body"] = dict(self.config["extra_body"] or {})
        self.config["extra_headers"] = dict(self.config["extra_headers"] or {})
        self._lock = threading.Lock()

    def _api_key(self) -> str | None:
        return self.config["api_key"] or os.environ.get(self.config["api_key_env"])

    def _base_url(self) -> str:
        """The endpoint, from ``base_url_env`` if that env var is set, else ``base_url``."""
        env = self.config["base_url_env"]
        if env and os.environ.get(env):
            return os.environ[env]
        return self.config["base_url"]

    @property
    def client(self) -> Any:
        with self._lock:
            if self._client is None:
                import httpx
                key = self._api_key()
                headers = {"Authorization": f"Bearer {key}"} if key else {}
                # extra_headers last, so a self-hosted/gateway deployment can add (or override)
                # headers; the key value itself is never logged or put in repr.
                headers.update(self.config["extra_headers"])
                self._client = httpx.Client(base_url=self._base_url().rstrip("/"),
                                            headers=headers, timeout=self.config["timeout_s"])
            return self._client

    def request_settings(self, tools: Sequence[ToolDef]) -> dict[str, Any]:
        """Everything but the messages; identical for every request of a session."""
        c = self.config
        settings: dict[str, Any] = {"model": c["model"], "temperature": c["temperature"]}
        if c["max_tokens"] is not None:
            settings["max_tokens"] = c["max_tokens"]
        if c["top_p"] is not None:
            settings["top_p"] = c["top_p"]
        if tools:
            settings["tools"] = [{"type": "function", "function": {
                "name": t.name, "description": t.description,
                "parameters": dict(t.input_schema)}} for t in tools]
            settings["tool_choice"] = "auto"
            settings["parallel_tool_calls"] = False
        settings.update(c["extra_body"])
        return settings

    def send(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """One chat-completions request; returns the parsed JSON response.

        Raises ``httpx.HTTPStatusError`` on a non-2xx status, classified by the session.
        """
        headers = self.episode_request_headers(self.config["episode_header"])
        response = self.client.post("/chat/completions", json=dict(body),
                                    headers=headers or None)
        response.raise_for_status()
        return response.json()

    def open(self, system: str, tools: Sequence[ToolDef]) -> ApiSession:
        return ApiSession(self, system, tools)

    def preflight(self) -> list[str]:
        problems = []
        if self._client is None:
            try:
                import httpx  # noqa: F401
            except ImportError:
                problems.append("httpx is missing: pip install 'hiagent[openai]'")
            if not self._api_key():
                problems.append(f"{self.config['api_key_env']} is not set")
            env = self.config["base_url_env"]
            if env and not os.environ.get(env):
                problems.append(f"{env} is not set")
        return problems
