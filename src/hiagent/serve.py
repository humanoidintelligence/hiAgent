"""``hiagent serve``: a resident HTTP service that runs an agent over MCP for one episode.

This is the *method-environment* half of the policy/env split. The agent runs here, in hiAgent's own
environment, and reaches the robot only over MCP: a caller (hiBench's ``HiAgentPolicy`` in remote
mode) opens an MCP server wrapping its evaluator and ``POST``\\ s an episode; this service connects to
that MCP URL, drives the agent to the end, and returns a :class:`~hiagent.run.RunResult` as JSON.

The agent-driving core (:func:`build_and_run`, :func:`drive_agent_over_mcp`) lives here; both
:func:`hiagent.bench.run_on_robot` and the hiBench glue (``examples/benchmark/hibench_policy.py``,
remote mode) reuse it. Neither this module nor :mod:`hiagent.bench` imports hibench — the policy that
scores a run is glue outside the package. Nothing at module load pulls ``anthropic`` or the ``mcp``
client: the backend and the MCP connector are imported lazily inside the functions that use them, so
an ``import hiagent.serve`` (or ``hiagent.bench``) stays light.

The HTTP layer is the standard library's :class:`~http.server.ThreadingHTTPServer`, so one process
serves many sessions concurrently (a thread per request) with no extra dependency. Each session
connects to its own ``mcp_url`` and shares no state with the others.

Endpoints:

* ``POST /episodes`` with ``{mcp_url, instruction, config, limits, episode, include_events}`` runs one
  episode and blocks until it finishes, returning ``{id, answer, stop_reason, usage, latency_s,
  cost_usd, steps, summary}`` (and ``events`` when ``include_events`` is set). Images are never
  returned; an agent that wants to keep frames saves them in this environment.
* ``DELETE /episodes/<id>`` cancels a running episode through its :class:`~hiagent.run.RunHandle`.

The service binds ``127.0.0.1`` by default; another host exposes robot control to that network.
"""
from __future__ import annotations

import json
import threading
import traceback
import uuid
from collections.abc import Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from hiagent.run import CodeTask, Limits, RunHandle, RunResult, new_handle, run

#: Tool categories served to the agent. ``episode`` (reset) is withheld — the caller owns reset.
AGENT_TOOL_CATEGORIES = ("observe", "act", "skill")
#: The observation tool whose images feed ``camera:``/``image:`` references.
OBSERVATION_TOOL = "get_observation"


def build_and_run(host: Sequence[Any], instruction: str, *, config: Mapping[str, Any],
                  cameras: Sequence[str] = (), limits: Limits | None = None,
                  handle: RunHandle | None = None) -> RunResult:
    """Build the agent named in ``config`` over host tools ``host`` and run it to the end.

    The shared core of :func:`hiagent.bench.run_on_robot` (in-process tools) and
    :func:`drive_agent_over_mcp` (tools from an MCP server). The caller owns the tools' lifetime
    (closing them afterward) and any episode-over bookkeeping; this function only builds and runs.

    Args:
        host: The robot tools as :class:`~hiagent.tools.base.HostTool`\\ s, already connected.
        instruction: The task text for the agent.
        config: At least ``agent`` (a registry name). Optional: ``backend`` (default ``"claude"``),
            ``prompt``, ``settings``, ``observation_tool``, ``episode_id``, ``backend_options``.
        cameras: Camera names, so a tool-call agent keys captured images by name.
        limits: Budgets, passed through to :func:`hiagent.run.run`.
        handle: A :class:`RunHandle` for cross-thread cancel.

    Raises:
        ValueError: The agent is unknown, or it needs a tool ``host`` does not provide
            (:func:`hiagent.agents.check_tools`), raised before the model runs.
    """
    from hiagent.agents import build_agent, check_tools, get_agent
    from hiagent.backends.model.base import create_backend
    from hiagent.tools.mcp_bridge import McpBridge
    from hiagent.types import ActionSpec, EpisodeContext

    agent_name = config["agent"]
    spec = get_agent(agent_name)
    backend_name = config.get("backend", "claude")
    check_tools(agent_name, [t.definition.name for t in host])
    backend = create_backend(backend_name, dict(config.get("backend_options", {})))
    agent = build_agent(agent_name, backend, prompt=config.get("prompt"),
                        config=config.get("settings", {}), agent_id=agent_name)

    cams = list(cameras)
    bridge = McpBridge(list(host), instruction=instruction, cameras=cams,
                       observation_tool=config.get("observation_tool", OBSERVATION_TOOL))
    # action_spec is placeholder metadata: the agent discovers the real action layout from
    # describe_robot over the tools. cameras are passed so a tool-call agent keys its images by name.
    context = EpisodeContext(action_spec=ActionSpec(size=1, description=instruction),
                             cameras=tuple(cams))
    task = CodeTask(context=context, bridge=bridge,
                    episode_id=config.get("episode_id", "serve"))
    tools = list(host) if spec.tools_via == "tools" else ()
    return run(task, agent=agent, backend=backend_name, tools=tools, limits=limits, handle=handle)


def drive_agent_over_mcp(mcp_url: Any, instruction: str, *, config: Mapping[str, Any],
                         limits: Limits | None = None, handle: RunHandle | None = None,
                         headers: Mapping[str, str] | None = None) -> RunResult:
    """Connect to an MCP server at ``mcp_url``, drive the agent to the end, and return its result.

    ``mcp_url`` is a URL, or a :class:`hiagent.tools.mcp.StdioServer` to start as a subprocess for
    the run (``hiagent run --mcp-stdio``); the HTTP endpoint only accepts URLs. ``headers`` go with
    every request to a URL server (``hiagent run`` sends a bearer token from ``HIAGENT_MCP_TOKEN``);
    the HTTP endpoint never forwards its own credentials to a caller-supplied URL.

    The server-side counterpart of the in-process :func:`hiagent.bench.run_on_robot`: the robot
    tools come from :func:`hiagent.tools.mcp.connect_mcp` instead of a local ``RobotTools``. Reset is
    never among them — the caller's evaluator owns the episode protocol, and ends the episode by
    refusing commands, which reaches the agent as tool errors so it stops on its own.
    """
    from hiagent.tools.mcp import connect_mcp

    client, host = connect_mcp(mcp_url, headers=headers) if headers else connect_mcp(mcp_url)
    cameras = list(config.get("cameras") or [])
    try:
        return build_and_run(host, instruction, config=config, cameras=cameras,
                             limits=limits, handle=handle)
    finally:
        client.close()


def result_to_json(result: RunResult, episode_id: str, *, include_events: bool = False,
                   image_params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Serialize a :class:`RunResult` for the HTTP response. Images are never included."""
    body: dict[str, Any] = {
        "id": episode_id,
        "answer": result.answer,
        "stop_reason": result.stop_reason,
        "usage": result.usage.to_dict(),
        "latency_s": result.latency_s,
        "cost_usd": result.cost_usd,
        "steps": result.steps,
        "summary": result.summary,
    }
    if result.tool_stats:
        body["tool_stats"] = result.tool_stats
    if include_events:
        body["events"] = result.events
    if image_params:
        # Echo the image size/quality the agent's config carried, so the caller can record the exact
        # parameters the MCP server was opened with (plan, negotiation result #3).
        body["image"] = dict(image_params)
    return body


def _image_params(config: Mapping[str, Any]) -> dict[str, Any]:
    return {k: config[k] for k in ("image_max_side", "image_quality") if k in config}


class EpisodeServer(ThreadingHTTPServer):
    """A threading HTTP server that tracks running episodes so a ``DELETE`` can cancel one."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int]) -> None:
        super().__init__(server_address, _Handler)
        self._episodes: dict[str, RunHandle] = {}
        self._lock = threading.Lock()

    def register(self, episode_id: str, handle: RunHandle) -> None:
        with self._lock:
            self._episodes[episode_id] = handle

    def unregister(self, episode_id: str) -> None:
        with self._lock:
            self._episodes.pop(episode_id, None)

    def cancel(self, episode_id: str) -> bool:
        with self._lock:
            handle = self._episodes.get(episode_id)
        if handle is None:
            return False
        handle.cancel()
        return True


class _Handler(BaseHTTPRequestHandler):
    server_version = "hiagent-serve"

    def log_message(self, *args: Any) -> None:
        """Silence the default stderr access log."""

    def _send(self, status: int, body: Mapping[str, Any]) -> None:
        payload = json.dumps(body, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/episodes":
            self._send(404, {"error": f"no route for POST {self.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, TypeError) as exc:
            self._send(400, {"error": f"bad request body: {exc}"})
            return

        mcp_url = req.get("mcp_url")
        instruction = req.get("instruction", "")
        config = req.get("config") or {}
        if not mcp_url or "agent" not in config:
            self._send(400, {"error": "need mcp_url and config.agent"})
            return

        limits = _limits_from(req.get("limits"))
        episode_id = uuid.uuid4().hex
        handle = new_handle()
        server: EpisodeServer = self.server  # type: ignore[assignment]
        server.register(episode_id, handle)
        try:
            result = drive_agent_over_mcp(mcp_url, instruction, config=config,
                                          limits=limits, handle=handle)
        except ValueError as exc:  # unknown agent / missing tool: a client error, before the model
            self._send(400, {"id": episode_id, "error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001 - report any run failure as a 500 with the message
            traceback.print_exc()  # server-side detail; the response body carries only type+message
            self._send(500, {"id": episode_id, "error": f"{type(exc).__name__}: {exc}"})
            return
        finally:
            server.unregister(episode_id)
        self._send(200, result_to_json(result, episode_id,
                                       include_events=bool(req.get("include_events")),
                                       image_params=_image_params(config)))

    def do_DELETE(self) -> None:
        parts = self.path.strip("/").split("/")
        if len(parts) != 2 or parts[0] != "episodes":
            self._send(404, {"error": f"no route for DELETE {self.path}"})
            return
        server: EpisodeServer = self.server  # type: ignore[assignment]
        found = server.cancel(parts[1])
        self._send(200 if found else 404, {"id": parts[1], "cancelled": found})


def _limits_from(raw: Any) -> Limits | None:
    if not raw:
        return None
    return Limits(max_policy_calls=raw.get("max_policy_calls"),
                  wall_clock_s=raw.get("wall_clock_s"))


def serve(host: str = "127.0.0.1", port: int = 8021) -> None:
    """Start the resident episode server and serve until interrupted (blocking)."""
    server = EpisodeServer((host, port))
    print(f"hiagent serve listening on http://{host}:{port} (POST /episodes, DELETE /episodes/<id>)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ("EpisodeServer", "build_and_run", "drive_agent_over_mcp", "result_to_json", "serve")
