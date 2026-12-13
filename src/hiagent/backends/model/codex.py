"""GPT models through the Codex CLI app-server (JSON-RPC over stdio).

Adapted from starRoboEval ``AgentPolicies/gpt6_astra/tools/`` (``codex_app_server.py``,
``codex_config.py``, ``persistent_runtime.py``; MIT, StarVLA Team). One app-server child and one
thread per session; the agent's tools are the thread's ``dynamicTools``, so every tool call
arrives as an ``item/tool/call`` request that the host answers. Shell is kept off by giving the
child a read-only permission profile with no network, and web search, MCP servers, project docs
and optional features are switched off by ``-c`` overrides. The child gets only a small
environment allowlist; the existing ``codex login`` is reused. No Python dependency: only the
``codex`` binary on ``PATH`` (tested against the protocol of Codex CLI 0.154.0).

Differences from the reference, kept small on purpose: no effective-config verification
(``config/read``) and no second launch to disable inherited MCP servers by name; inherited
servers are disabled with ``mcp_servers={}`` only. A session that sees an ``mcpToolCall``,
``webSearch`` or approval request fails instead.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hiagent.backends.model.base import Backend, Image, Part, Session, Text, ToolDef, Turn
from hiagent.types import AgentError, Usage

PERMISSIONS = "hiagent_tool_only"
ENVIRONMENT = ("HOME", "CODEX_HOME", "USER", "LOGNAME", "PATH", "TMPDIR", "TZ", "LANG", "LC_ALL")
TOKEN_FIELDS = {"input_tokens": "inputTokens", "output_tokens": "outputTokens",
                "cache_read_input_tokens": "cachedInputTokens"}
OUT_OF_SCOPE_ITEMS = ("webSearch", "mcpToolCall", "collabAgentToolCall", "commandExecution")

DEFAULTS: dict[str, Any] = {
    "model": "gpt-6-astra",
    "provider": "openai",
    "reasoning_effort": "high",
    "timeout_s": 900,
    "executable": "codex",
    "network_continuations": 20,
    "network_backoff_s": 10,
    "overload_max_attempts": 10,
    "overload_backoff_s": 30,
    "rpc_timeout_s": 30,
}

DISABLED_FEATURES = ("apps", "plugins", "browser_use", "computer_use", "multi_agent",
                     "multi_agent_v2", "hooks", "goals", "memories", "skill_search",
                     "skill_mcp_dependency_install", "request_permissions_tool",
                     "image_generation", "tool_suggest", "remote_control", "remote_plugin",
                     "auth_elicitation", "shell_tool", "code_mode_host")


def _toml(value: Any) -> str:
    """A TOML value for a ``-c key=value`` override (strings, bools, ints, lists, tables)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(k)} = {_toml(v)}" for k, v in value.items()) + "}"
    raise TypeError(f"cannot write {type(value).__name__} as TOML")


def launch_settings(workdir: Path, model: str, provider: str, effort: str) -> dict[str, Any]:
    runtime = workdir.parent / "runtime"
    settings: dict[str, Any] = {
        "model": model, "model_provider": provider, "model_reasoning_effort": effort,
        "approval_policy": "never",
        "default_permissions": PERMISSIONS,
        f"permissions.{PERMISSIONS}.filesystem": {":minimal": "read", str(workdir): "read"},
        f"permissions.{PERMISSIONS}.network.enabled": False,
        "shell_environment_policy.inherit": "none",
        "allow_login_shell": False,
        "web_search": "disabled", "mcp_servers": {}, "project_doc_max_bytes": 0, "notify": [],
        "agents.enabled": False, "history.persistence": "none",
        "sqlite_home": str(runtime / "db"), "log_dir": str(runtime / "logs"),
        "features.view_image": False, "features.skip_host_skill_discovery": True,
    }
    for feature in DISABLED_FEATURES:
        settings[f"features.{feature}"] = False
    return settings


def launch_command(executable: str, workdir: Path, model: str, provider: str,
                   effort: str) -> list[str]:
    argv = [executable, "app-server", "--stdio", "--strict-config"]
    for key, value in launch_settings(workdir, model, provider, effort).items():
        argv += ["-c", f"{key}={_toml(value)}"]
    return argv


def child_environment(source: Mapping[str, str] | None = None) -> dict[str, str]:
    """Only CLI, login-path and locale variables; never API keys or other credentials."""
    source = os.environ if source is None else source
    return {name: source[name] for name in ENVIRONMENT if name in source}


def is_overload(error: Any) -> bool:
    return isinstance(error, dict) and error.get("codexErrorInfo") == "serverOverloaded"


def is_network(error: Any) -> bool:
    """A connection or stream failure that a same-thread continuation may recover."""
    if isinstance(error, dict) and isinstance(error.get("codexErrorInfo"), dict):
        info = error["codexErrorInfo"]
        allowed = {"httpConnectionFailed", "responseStreamConnectionFailed",
                   "responseStreamDisconnected"}
        if len(info) != 1 or next(iter(info)) not in allowed:
            return False
        status = (next(iter(info.values())) or {}).get("httpStatusCode")
        return status is None or not (400 <= status < 500 and status != 408)
    text = json.dumps(error).lower()
    if any(word in text for word in ("quota", "usage limit", "unauthorized", "authentication",
                                     "invalid api key", "permission denied", "safety")):
        return False
    return any(word in text for word in ("stream disconnected", "network error",
                                         "connection reset", "connection closed",
                                         "connection timed out"))


class AppServer:
    """The app-server child: newline-delimited JSON-RPC on stdin/stdout, in its own process group."""

    def __init__(self, argv: Sequence[str], cwd: Path, env: Mapping[str, str]) -> None:
        self.proc = subprocess.Popen(list(argv), cwd=str(cwd), env=dict(env),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
        self._ids = 0
        self._lock = threading.Lock()
        self._responses: dict[int, queue.Queue[dict[str, Any]]] = {}
        self.events: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if not isinstance(message, dict):
                continue
            if "id" in message and "method" not in message:  # a response to our request
                waiter = self._responses.pop(message["id"], None)
                if waiter is not None:
                    waiter.put(message)
                continue
            self.events.put(message)  # a notification or a server request
        # End of stream: wake every pending request instead of letting it wait out its timeout.
        with self._lock:
            waiters, self._responses = list(self._responses.values()), {}
        for waiter in waiters:
            waiter.put({"exited": True})
        self.events.put(None)

    def _write(self, message: Mapping[str, Any]) -> None:
        assert self.proc.stdin is not None
        with self._lock:
            try:
                self.proc.stdin.write((json.dumps(message) + "\n").encode())
                self.proc.stdin.flush()
            except (BrokenPipeError, ValueError, OSError):
                raise AgentError("app_server_closed", "the app-server is not running") from None

    def request(self, method: str, params: Mapping[str, Any], timeout: float) -> dict[str, Any]:
        with self._lock:
            self._ids += 1
            ident = self._ids
            waiter: queue.Queue[dict[str, Any]] = queue.Queue(1)
            self._responses[ident] = waiter
        self._write({"id": ident, "method": method, "params": dict(params)})
        try:
            response = waiter.get(timeout=timeout)
        except queue.Empty:
            self._responses.pop(ident, None)
            raise AgentError("rpc_timeout", method) from None
        if response.get("exited"):
            raise AgentError("app_server_exited", f"{method}: the app-server exited")
        if "error" in response:
            raise AgentError("rpc_error", f"{method}: {response['error'].get('message', '')}"[:200])
        return response.get("result") or {}

    def notify(self, method: str, params: Mapping[str, Any]) -> None:
        self._write({"method": method, "params": dict(params)})

    def reply(self, ident: Any, result: Mapping[str, Any]) -> None:
        self._write({"id": ident, "result": dict(result)})

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(5)
        for stream in (self.proc.stdin, self.proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass


def _input_items(parts: Sequence[Part], *, tool_result: bool) -> list[dict[str, Any]]:
    """turn/start input items, or a tool reply's contentItems (the two use different names)."""
    items = []
    for part in parts:
        if isinstance(part, Text):
            items.append({"type": "inputText", "text": part.text} if tool_result
                         else {"type": "text", "text": part.text})
        elif isinstance(part, Image):
            items.append({"type": "inputImage", "imageUrl": part.data_uri()} if tool_result
                         else {"type": "image", "url": part.data_uri()})
    return items


class CodexSession(Session):
    def __init__(self, backend: CodexBackend, system: str, tools: Sequence[ToolDef]) -> None:
        self.backend = backend
        self.config = backend.config
        self.system = system
        self.tools = [{"type": "function", "name": t.name, "description": t.description,
                       "inputSchema": dict(t.input_schema)} for t in tools]
        self.server: AppServer | None = None
        self.thread_id: str | None = None
        self.turn_id: str | None = None
        self.reported: dict[str, Any] = {}
        self.pending_rpc: Any = None
        self.pending_call: str | None = None
        self.seen_calls: set = set()
        self.tokens: dict[str, int] | None = None
        self.watermark: dict[str, int] = {k: 0 for k in TOKEN_FIELDS}
        self.network_streak = 0
        self.overload_streak = 0
        self._closed = threading.Event()
        self._server_lock = threading.Lock()
        self._tmp = tempfile.TemporaryDirectory(prefix="hiagent-codex-")
        self.workdir = Path(self._tmp.name) / "workspace"
        self.workdir.mkdir()
        (self.workdir.parent / "runtime").mkdir()

    # Session API

    def begin(self, parts: Sequence[Part]) -> Turn:
        self._boot()
        self._start_turn(parts)
        return self._wait()

    def answer(self, call_id: str, parts: Sequence[Part], is_error: bool = False) -> Turn:
        if call_id != self.pending_call or self.pending_rpc is None or self.server is None:
            raise AgentError("stale_call", f"no pending call {call_id!r}")
        rpc, self.pending_rpc, self.pending_call = self.pending_rpc, None, None
        self.server.reply(rpc, {"success": not is_error,
                                "contentItems": _input_items(parts, tool_result=True)})
        return self._wait()

    def nudge(self, parts: Sequence[Part]) -> Turn:
        if self.pending_rpc is not None and self.server is not None:  # never run an open call
            self.server.reply(self.pending_rpc, {"success": False, "contentItems": [
                {"type": "inputText", "text": "not executed"}]})
            self.pending_rpc = self.pending_call = None
        self._start_turn(parts)
        return self._wait()

    def close(self) -> None:
        # Under the lock so a close racing _boot either sees the server or stops it being made.
        with self._server_lock:
            self._closed.set()
            server = self.server
        if server is not None:
            server.close()
            server.events.put(None)
        self._tmp.cleanup()

    def describe(self) -> dict[str, Any]:
        return {"backend": "codex", "model": self.config["model"],
                "reasoning_effort": self.config["reasoning_effort"],
                "reported": self.reported, "tools": [t["name"] for t in self.tools],
                "cumulative_tokens": self.tokens}

    # Protocol

    def _boot(self) -> None:
        c = self.config
        argv = launch_command(self.backend.executable(), self.workdir, c["model"], c["provider"],
                              c["reasoning_effort"])
        with self._server_lock:
            if self._closed.is_set():
                raise AgentError("cancelled", "session closed")
            self.server = AppServer(argv, self.workdir, child_environment())
        timeout = c["rpc_timeout_s"]
        self.server.request("initialize", {"clientInfo": {"name": "hiagent", "version": "1"},
                                           "capabilities": {"experimentalApi": True}}, timeout)
        self.server.notify("initialized", {})
        answer = self.server.request("thread/start", {
            "cwd": str(self.workdir), "model": c["model"], "modelProvider": c["provider"],
            "config": {"model_reasoning_effort": c["reasoning_effort"]},
            "developerInstructions": self.system, "dynamicTools": self.tools,
            "ephemeral": True, "allowProviderModelFallback": False, "approvalPolicy": "never",
            "permissions": PERMISSIONS, "runtimeWorkspaceRoots": [str(self.workdir)]}, timeout)
        thread = answer.get("thread") or {}
        if not isinstance(thread.get("id"), str):
            raise AgentError("thread_start_failed", "no thread id")
        if answer.get("model") not in (None, c["model"]):
            raise AgentError("model_mismatch", f"app-server reports {answer.get('model')!r}")
        self.thread_id = thread["id"]
        self.reported = {k: answer.get(k) for k in ("model", "modelProvider", "reasoningEffort")}

    def _start_turn(self, parts: Sequence[Part]) -> None:
        assert self.server is not None
        result = self.server.request("turn/start", {
            "threadId": self.thread_id, "model": self.config["model"],
            "effort": self.config["reasoning_effort"],
            "input": _input_items(parts, tool_result=False), "approvalPolicy": "never",
            "permissions": PERMISSIONS, "cwd": str(self.workdir),
            "runtimeWorkspaceRoots": [str(self.workdir)]}, self.config["rpc_timeout_s"])
        turn = result.get("turn") or {}
        if not isinstance(turn.get("id"), str):
            raise AgentError("turn_start_failed", "no turn id")
        self.turn_id = turn["id"]

    def _usage(self, requests: int) -> Usage:
        if self.tokens is None:
            return Usage(requests=requests, complete=False)
        delta = {k: self.tokens[k] - self.watermark[k] for k in TOKEN_FIELDS}
        self.watermark = dict(self.tokens)
        return Usage(requests=requests, **delta)

    def _wait(self) -> Turn:
        """Read events until the model calls a tool or its turn ends without one."""
        assert self.server is not None
        deadline = time.monotonic() + self.config["timeout_s"]
        text: list[str] = []
        error: Any = None
        while True:
            if self._closed.is_set():
                raise AgentError("cancelled", "session closed")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AgentError("action_wait_timeout", "no tool call within timeout_s")
            try:
                event = self.server.events.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if event is None:
                if self._closed.is_set():
                    raise AgentError("cancelled", "session closed")
                raise AgentError("app_server_exited", "the app-server stream ended")
            method, params = event.get("method"), event.get("params") or {}
            if params.get("threadId") not in (None, self.thread_id):
                raise AgentError("foreign_event", "event for another thread")
            if method == "thread/tokenUsage/updated":
                self._token_update(params)
            elif method == "model/rerouted":
                raise AgentError("model_rerouted", "the provider rerouted the model")
            elif method == "item/tool/call":
                call_id = params.get("callId")
                if (params.get("turnId") != self.turn_id or not isinstance(call_id, str)
                        or call_id in self.seen_calls or "id" not in event):
                    raise AgentError("stale_call", "stale or duplicated tool call")
                self.seen_calls.add(call_id)
                self.pending_rpc, self.pending_call = event["id"], call_id
                self.network_streak = self.overload_streak = 0
                return Turn(kind="tool_call", call_id=call_id, name=params.get("tool"),
                            arguments=params.get("arguments"), stop="tool_use",
                            text="".join(text), usage=self._usage(1))
            elif method in ("item/started", "item/completed"):
                item = params.get("item") or {}
                if params.get("turnId") == self.turn_id:
                    if item.get("type") in OUT_OF_SCOPE_ITEMS:
                        raise AgentError("out_of_scope_tool", str(item.get("type")))
                    if method == "item/completed" and item.get("type") == "agentMessage":
                        text.append(str(item.get("text") or ""))
            elif method == "error":
                error = params.get("error", params)
                if not is_overload(error) and not is_network(error) and params.get("willRetry") is not True:
                    raise AgentError("turn_error", "app-server reported an unrecoverable error")
            elif method == "turn/completed":
                turn = params.get("turn") or {}
                if turn.get("id") != self.turn_id:
                    continue
                status = turn.get("status")
                failure = turn.get("error") or error
                if status == "completed":
                    return Turn(kind="ended", stop="end_turn", text="".join(text),
                                usage=self._usage(1))
                if status == "failed" and is_overload(failure):
                    self._retry("overload")
                elif status == "failed" and is_network(failure):
                    self._retry("network")
                else:
                    raise AgentError("turn_failed", f"turn ended with status {status!r}")
                error = None
                self._start_turn([Text("Continue the same episode from the last packet; "
                                       "call the tool now.")])
                deadline = time.monotonic() + self.config["timeout_s"]
            elif "id" in event and "method" in event:
                raise AgentError("unexpected_request", f"app-server asked {method!r}")

    def _retry(self, kind: str) -> None:
        if self.pending_rpc is not None:
            raise AgentError("ambiguous_retry", "a tool call is still open")
        if kind == "overload":
            if self.overload_streak >= self.config["overload_max_attempts"] - 1:
                raise AgentError("overload_attempts_exhausted")
            self.overload_streak += 1
            wait = self.config["overload_backoff_s"]
        else:
            if self.network_streak >= self.config["network_continuations"]:
                raise AgentError("network_continuations_exhausted")
            self.network_streak += 1
            wait = self.config["network_backoff_s"]
        if self._closed.wait(wait):
            raise AgentError("cancelled", "session closed")

    def _token_update(self, params: Mapping[str, Any]) -> None:
        total = (params.get("tokenUsage") or {}).get("total") or {}
        values = {k: total.get(name) for k, name in TOKEN_FIELDS.items()}
        if not all(isinstance(v, int) and v >= 0 for v in values.values()):
            raise AgentError("invalid_token_counters")
        if self.tokens is None and not any(values.values()):
            return  # placeholder before the first real report
        if self.tokens is not None and any(values[k] < self.tokens[k] for k in TOKEN_FIELDS):
            raise AgentError("token_counters_decreased")
        self.tokens = values  # type: ignore[assignment]


class CodexBackend(Backend):
    """Settings: see :data:`DEFAULTS`. ``executable`` may point at a fake app-server for tests."""

    name = "codex"

    def __init__(self, config: Mapping[str, Any]) -> None:
        unknown = set(config) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown codex backend settings: {sorted(unknown)}")
        self.config: dict[str, Any] = {**DEFAULTS, **config}

    def executable(self) -> str:
        found = shutil.which(self.config["executable"])
        if found is None:
            raise AgentError("codex_missing", f"{self.config['executable']!r} is not on PATH")
        return found

    def open(self, system: str, tools: Sequence[ToolDef]) -> CodexSession:
        return CodexSession(self, system, tools)

    def preflight(self) -> list[str]:
        executable = shutil.which(self.config["executable"])
        if executable is None:
            return [f"{self.config['executable']!r} is not on PATH (install the Codex CLI)"]
        try:
            out = subprocess.run([executable, "login", "status"], check=False, capture_output=True, text=True,
                                 timeout=30, env=child_environment())
        except (OSError, subprocess.TimeoutExpired) as exc:
            return [f"codex login status failed: {type(exc).__name__}"]
        if out.returncode != 0:
            return ["codex is not logged in: run `codex login`"]
        return []
