"""Command line: ``hiagent agents`` / ``hiagent run`` / ``hiagent serve`` / ``hiagent preflight``.

``agents`` lists the registered agents with each agent's backends, whether it is wired or still a
stub, and the tools the caller must provide (and whether they go to the model directly or through
the cell's ``robot`` bridge); ``--all`` also lists agents from ``hiagent.agents`` entry points.
``run`` runs one task to the end — offline on the ``echo`` backend by default (no model, no robot),
or over MCP with a real backend. ``serve`` runs the episode HTTP server. ``preflight`` checks whether
hiAgent can run here (dependencies, backend credentials, optional MCP reachability) without changing
anything; see :mod:`hiagent.preflight`.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any


def list_registered_agents(include_external: bool = False) -> int:
    """Print every registered agent, sorted by name.

    Built-in agents only by default. ``include_external`` also discovers agents declared under the
    ``hiagent.agents`` entry-point group by installed packages; that loads those packages (and their
    dependencies), so it is off unless asked for.
    """
    from hiagent.agents import list_agents

    for spec in list_agents(include_external=include_external):
        mark = "wired" if spec.wired else "stub "
        backends = ",".join(spec.backends)
        tools = ",".join(spec.tools) or "-"
        print(f"  [{mark}] {spec.name:18} backends={backends}  "
              f"tools({spec.tools_via})={tools}  {spec.description}")
    if not include_external:
        print("  (built-in agents; pass --all to also list 'hiagent.agents' entry-point agents)")
    return 0


def serve_episodes(host: str, port: int) -> int:
    """Start the resident episode HTTP server (``hiagent serve``)."""
    from hiagent.serve import serve

    serve(host=host, port=port)
    return 0


def _echo_finish_responder() -> Any:
    """A responder for the ``echo`` backend that finishes at once, with no robot tools.

    The offline ``hiagent run`` has no model and no robot; it exercises the harness (registry,
    build, loop) rather than a real episode. This responder calls ``finish`` on the first turn, so
    any agent that drives a ``finish``-terminated tool loop stops cleanly with
    ``stop_reason="finished"``.
    """
    def responder(session: Any) -> Any:
        return session.new_call("finish", {"summary": "offline echo run (no model, no robot)",
                                           "outcome": "unknown"})
    return responder


def run_task(*, agent: str, task: str, backend: str, prompt: str | None, mcp: str | None,
             as_json: bool, max_calls: int | None, wall_clock_s: float | None,
             mcp_stdio: str | None = None) -> int:
    """Run one task to the end and print the result (``hiagent run``).

    Two modes. Offline (default, ``--backend echo``, no ``--mcp``): no model and no robot; builds the
    agent and drives the harness to a clean finish, to check an agent is wired and runnable here.
    Connected (``--mcp URL`` with a real backend such as ``claude`` / ``api``): connects to the MCP
    server, gives the agent its tools, and drives a real episode (reusing
    :func:`hiagent.serve.drive_agent_over_mcp`). ``--mcp-stdio "CMD ARGS"`` instead starts an MCP
    server as a subprocess and talks to it over stdin/stdout; the subprocess stops when the run ends.

    Exit codes: ``0`` the run completed (whatever the agent's outcome); ``2`` an argument or
    connection error (unknown agent/backend, bad agent path, MCP unreachable). Errors are reported on
    one line, not as a traceback.
    """
    from hiagent.agents import get_agent
    from hiagent.run import Limits

    try:
        get_agent(agent)  # validate agent name / path / entry point up front
    except ValueError as exc:
        print(f"run: {exc}", file=sys.stderr)
        return 2
    server: Any = mcp
    if mcp_stdio is not None:
        if mcp:
            print("run: give --mcp or --mcp-stdio, not both", file=sys.stderr)
            return 2
        try:
            server = _stdio_server(mcp_stdio)
        except ValueError as exc:
            print(f"run: --mcp-stdio: {exc}", file=sys.stderr)
            return 2

    limits = Limits(max_policy_calls=max_calls, wall_clock_s=wall_clock_s)
    config: dict[str, Any] = {"agent": agent, "backend": backend}
    if prompt is not None:
        config["prompt"] = prompt
    config["episode_id"] = "run"
    if backend == "echo":
        # No model: finish at once, so a connected echo run checks connect + build + loop.
        config["backend_options"] = {"responder": _echo_finish_responder()}

    try:
        if server:
            from hiagent.serve import drive_agent_over_mcp
            from hiagent.tools.mcp import bearer_headers
            headers = bearer_headers() if isinstance(server, str) else None
            extra = {"headers": headers} if headers else {}
            result = drive_agent_over_mcp(server, task, config=config, limits=limits, **extra)
        else:
            result = _run_offline(agent=agent, task=task, backend=backend, prompt=prompt,
                                  limits=limits)
    except ValueError as exc:  # unknown backend, bad config, connection refused surfaced as ValueError
        print(f"run: {exc}", file=sys.stderr)
        return 2
    except (OSError, ConnectionError) as exc:  # MCP unreachable
        print(f"run: could not reach MCP server {str(server)!r}: {exc}", file=sys.stderr)
        return 2

    if as_json:
        print(json.dumps({"answer": result.answer, "stop_reason": result.stop_reason,
                          "usage": result.usage.to_dict(), "steps": result.steps,
                          "latency_s": result.latency_s, "cost_usd": result.cost_usd,
                          "config_hash": result.config_hash,
                          "run_spec": result.run_spec}, indent=2))
    else:
        print(f"answer: {result.answer}")
        print(f"stop_reason: {result.stop_reason}")
        print(f"steps: {result.steps}  latency_s: {result.latency_s}  "
              f"requests: {result.usage.requests}")
        if result.config_hash:
            print(f"config_hash: {result.config_hash}")
    return 0


def _stdio_server(command_line: str) -> Any:
    """``"CMD ARGS"`` (shell-style quoting, no shell) to a :class:`~hiagent.tools.mcp.StdioServer`."""
    import shlex

    from hiagent.tools.mcp import StdioServer

    argv = shlex.split(command_line)
    if not argv:
        raise ValueError("empty command")
    return StdioServer(argv[0], tuple(argv[1:]))


def _run_offline(*, agent: str, task: str, backend: str, prompt: str | None, limits: Any) -> Any:
    """Build the agent on a model-only backend and drive it with no robot tools.

    Default is the ``echo`` backend with a finish-at-once responder; another own-loop backend can be
    named too, but the point of offline mode is ``echo`` (no credentials, no network). The agent gets
    an empty tool list and an :class:`~hiagent.tools.mcp_bridge.McpBridge` over no tools, which
    supplies the task text through ``observe()``.
    """
    from hiagent.agents import get_agent
    from hiagent.backends.model.base import create_backend
    from hiagent.run import CodeTask, run
    from hiagent.tools.mcp_bridge import McpBridge
    from hiagent.types import ActionSpec, EpisodeContext

    spec = get_agent(agent)  # resolves a built-in name, entry point, or pkg.module:object path
    backend_options: dict[str, Any] = {}
    if backend == "echo":
        backend_options["responder"] = _echo_finish_responder()
    backend_obj = create_backend(backend, backend_options)
    # Build from the resolved spec directly: a path/entry-point agent's declared name need not be
    # re-resolvable through build_agent (it is not in the built-in registry).
    agent_obj = spec.build(backend_obj, prompt=prompt, config={}, agent_id=spec.name)
    bridge = McpBridge([], instruction=task)
    context = EpisodeContext(action_spec=ActionSpec(size=1, description=task))
    task_obj = CodeTask(context=context, bridge=bridge, episode_id="run")
    return run(task_obj, agent=agent_obj, backend=backend, tools=(), limits=limits)


def run_preflight(*, agent: str | None, backend: str | None, mcp: list[str],
                  as_json: bool) -> int:
    """Check readiness and print a schema-1 report. Pure check: installs nothing, prints no
    credential values (only *set* / *not set*).

    Exit codes (shared across the hi stack): ``0`` ready, ``1`` a required item is missing,
    ``2`` an argument is wrong (an unknown ``--agent`` / ``--backend`` name). A wrong name still
    prints a valid report (the offending item is ``missing``) so a caller parsing ``--json`` is
    never left without output, but the process exits ``2`` to mark the argument error.
    """
    from hiagent import preflight

    arg_error = None
    if backend is not None and backend not in preflight.VALID_BACKENDS:
        arg_error = (f"unknown backend {backend!r}; "
                     f"known: {sorted(preflight.VALID_BACKENDS)}")
    if agent is not None:
        from hiagent.agents import get_agent
        try:
            get_agent(agent)
        except ValueError as exc:
            arg_error = str(exc)

    checks = preflight.run_checks(agent=agent, backend=backend, mcp=mcp)
    report = preflight.build_report(checks, agent=agent)
    ready = report["ready"]

    if as_json:
        print(json.dumps(report, indent=2))
    else:
        for c in checks:
            mark = "ok  " if c.status in preflight.READY_STATUSES else c.status.upper()
            req = "" if c.required else " (optional)"
            print(f"  [{mark}] {c.name}{req}: {c.detail}")
        if arg_error:
            print(f"preflight: argument error — {arg_error}")
        else:
            print("preflight: ready" if ready
                  else "preflight: not ready (a required check is missing)")

    if arg_error:
        return 2
    return 0 if ready else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hiagent")
    sub = parser.add_subparsers(dest="command", required=True)
    agents_p = sub.add_parser("agents", help="list registered agents")
    agents_p.add_argument("--all", "--external", dest="include_external", action="store_true",
                          help="also list agents from 'hiagent.agents' entry points (loads those "
                               "packages)")

    run_p = sub.add_parser("run", help="run one task to the end on a backend (offline echo by "
                                       "default, or over MCP)")
    run_p.add_argument("--agent", required=True,
                       help="a built-in name, an entry-point agent, or a 'pkg.module:object' path")
    run_p.add_argument("--task", required=True, help="the instruction text for the agent")
    run_p.add_argument("--backend", default="echo",
                       help="backend name (default echo; use claude/api with --mcp for a real run)")
    run_p.add_argument("--prompt", default=None, help="override the agent's default system prompt")
    run_p.add_argument("--mcp", default=None, metavar="URL",
                       help="connect to this MCP server for the robot/perception tools (real run); "
                            "a bearer token in $HIAGENT_MCP_TOKEN is sent as Authorization")
    run_p.add_argument("--mcp-stdio", default=None, metavar="COMMAND", dest="mcp_stdio",
                       help="start this command as an MCP server over stdin/stdout instead, e.g. "
                            "\"deskdive mcp --headless\" (quoted as one argument; no shell)")
    run_p.add_argument("--max-calls", type=int, default=None, dest="max_calls",
                       help="cap the number of policy calls")
    run_p.add_argument("--wall-clock-s", type=float, default=None, dest="wall_clock_s",
                       help="cap wall-clock seconds")
    run_p.add_argument("--json", dest="as_json", action="store_true",
                       help="machine-readable result (answer/stop_reason/usage/steps/latency_s)")

    serve_p = sub.add_parser("serve", help="run the episode HTTP server (POST/DELETE /episodes)")
    serve_p.add_argument("--host", default="127.0.0.1",
                         help="bind address; the default is local only, another host exposes "
                              "robot control to that network")
    serve_p.add_argument("--port", type=int, default=8021, help="listen port (default 8021)")

    pre_p = sub.add_parser(
        "preflight",
        help="check whether hiAgent can run here (dependencies, credentials, MCP); changes nothing")
    pre_p.add_argument("--agent", help="check a specific agent is registered and its backends")
    pre_p.add_argument("--backend", help="check only this backend (default: all known backends)")
    pre_p.add_argument("--mcp", action="append", default=[], metavar="URL",
                       help="also try to connect to this MCP server (repeatable; off by default)")
    pre_p.add_argument("--json", dest="as_json", action="store_true",
                       help="machine-readable output for an agent/CI")

    args: Any = parser.parse_args(argv)
    if args.command == "agents":
        return list_registered_agents(include_external=args.include_external)
    if args.command == "run":
        return run_task(agent=args.agent, task=args.task, backend=args.backend,
                        prompt=args.prompt, mcp=args.mcp, as_json=args.as_json,
                        max_calls=args.max_calls, wall_clock_s=args.wall_clock_s,
                        mcp_stdio=args.mcp_stdio)
    if args.command == "serve":
        return serve_episodes(args.host, args.port)
    if args.command == "preflight":
        return run_preflight(agent=args.agent, backend=args.backend, mcp=args.mcp,
                             as_json=args.as_json)
    parser.error(f"unknown command {args.command!r}")
    return 2  # unreachable; parser.error exits


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
