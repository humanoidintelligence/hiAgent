"""hiBench glue for hiAgent: the policy that scores a hiAgent agent through hiBench.

This is the method-side glue, kept out of the ``hiagent`` package so the core has no ``import
hibench`` (the core stays hibench-free). It lives in
``examples/benchmark/`` (files that wire hiAgent to the hi-series tools, prefixed by tool);
it is a plain script, loaded by hiBench's ``--policy path:Class``, importing ``hibench.policy`` /
``hibench.types`` and reusing hiAgent's hibench-free core (:func:`hiagent.bench.run_on_robot`,
``hiagent serve``).

Run it::

    hibench run libero \\
        --policy <hiAgent checkout>/examples/benchmark/hibench_policy.py:HiAgentPolicy \\
        -p agent=rpent -p backend=claude                 # in-process
    hibench run libero \\
        --policy .../examples/benchmark/hibench_policy.py:HiAgentPolicy \\
        -p agent=rpent -p endpoint=http://host:port       # remote (hiagent serve)

The run identity takes the class's ``name = "hiagent"`` (set explicitly below, never derived from
``__name__`` — hiBench loads this file under a random module name), so results stay
``--resume``/``merge``-compatible wherever the file lives. This file is self-contained: it imports
only the hiAgent core package, hibench and hirobot, never a sibling in ``examples/benchmark/`` (that
directory is not on ``sys.path``). The bench environment needs ``hibench`` and ``hirobot[mcp]``
(remote mode), and nothing from hiAgent's own model/MCP-client extras: the agent and ``connect_mcp``
live in the serve process.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hibench.policy import Policy

from hiagent import __version__
from hiagent.bench import _robot_done, run_on_robot
from hiagent.run import Limits
from hiagent.serve import AGENT_TOOL_CATEGORIES


def _self_report(SelfReport: Any, *, answer: str, stop_reason: str,
                 summary: Mapping[str, Any] | None = None, usage: Mapping[str, Any] | None = None,
                 steps: int | None = None, latency_s: float | None = None,
                 cost_usd: float | None = None, events: Any = None,
                 tool_stats: Mapping[str, Any] | None = None) -> Any:
    """Build a hibench ``SelfReport`` from a run's result.

    ``SelfReport`` carries ``success``, ``summary`` and a ``metrics`` dict (all recorded next to the
    evaluator's verdict, never scored). The structured numbers — token usage, steps, latency, cost,
    and the multi-tool-call counts — go into ``metrics`` (landing in the record's ``self_metrics``);
    a compact line is also folded into ``summary`` so they are legible in ``self_summary``.
    ``success`` is the agent's own ``finish`` outcome, not a scoring signal.
    """
    # The agent's finish verdict lives at summary["finish"]["outcome"] (FinishTool.declared, or None
    # when finish was never called). Earlier code read summary["outcome"], one level too shallow, so
    # success was always None.
    finish = (summary or {}).get("finish")
    finish = finish if isinstance(finish, Mapping) else {}
    outcome = finish.get("outcome")
    success = True if outcome == "success" else False if outcome == "failure" else None
    said = finish.get("summary") or (summary or {}).get("summary") or answer or stop_reason or ""
    metrics: dict[str, Any] = {}
    bits: list[str] = []
    if steps is not None:
        metrics["steps"] = steps
        bits.append(f"steps={steps}")
    if usage:
        metrics["usage"] = dict(usage)
    tokens = _usage_brief(usage)
    if tokens:
        bits.append(tokens)
    if latency_s is not None:
        metrics["latency_s"] = latency_s
        bits.append(f"latency_s={latency_s}")
    if cost_usd is not None:
        metrics["cost_usd"] = cost_usd
        bits.append(f"cost_usd={cost_usd}")
    if tool_stats:
        metrics.update(tool_stats)  # multi_tool_turns / tool_calls_executed / tool_calls_skipped
        bits.append("tool_calls(executed={}, skipped={}, multi_turns={})".format(
            tool_stats.get("tool_calls_executed", 0), tool_stats.get("tool_calls_skipped", 0),
            tool_stats.get("multi_tool_turns", 0)))
    if events:
        bits.append(f"events={len(events)}")
    text = f"{said} [{', '.join(bits)}]" if bits else said
    return SelfReport(success=success, summary=text, metrics=metrics)


def _episode_id(episode: Any) -> str | None:
    """``t{task_id}-r{trial}`` for one hiBench episode, or ``None`` if either part is missing.

    The id the run carries (the ``api`` backend sends it as ``X-Episode-Id``), so a recorder in front
    of the model service can join each model call to the ``(task_id, trial)`` row in hiBench's
    ``episodes.jsonl``. The format is a fixed convention shared with that recorder; keep it stable.
    """
    task_id = getattr(getattr(episode, "task", None), "task_id", None)
    trial = getattr(episode, "trial", None)
    if task_id is None or trial is None:
        return None
    return f"t{task_id}-r{trial}"


def _with_episode_id(config: Mapping[str, Any], episode: Any) -> dict[str, Any]:
    """``config`` plus this episode's ``episode_id`` (an explicit one in ``config`` wins)."""
    eid = _episode_id(episode)
    out = dict(config)
    if eid is not None:
        out.setdefault("episode_id", eid)
    return out


def _usage_brief(usage: Mapping[str, Any] | None) -> str:
    """``in/out/total`` token counts from a serialized ``Usage``, or ``""`` if none are set."""
    if not usage:
        return ""
    inp, out = usage.get("input_tokens"), usage.get("output_tokens")
    parts = []
    if inp is not None:
        parts.append(f"in={inp}")
    if out is not None:
        parts.append(f"out={out}")
    if usage.get("requests"):
        parts.append(f"requests={usage['requests']}")
    return "tokens(" + ", ".join(parts) + ")" if parts else ""


class HiAgentPolicy(Policy):
    """The hiBench policy that runs a hiAgent agent. Loaded via ``--policy <this file>:HiAgentPolicy``.

    One policy instance per run. ``options`` carry the config hiBench's ``run_spec`` needs: ``agent``,
    ``backend``, ``prompt``, ``settings`` and the model id are the run's *identity*; ``endpoint`` is a
    *location* (hiBench's :attr:`~hibench.policy.Policy.location_options` already lists it), so it
    stays out of identity and workers on different ports still merge. The agent emits many actions per
    observation, so this overrides ``rollout`` rather than ``act``: it owns connect / ``reset`` /
    disconnect (the agent never sees ``reset``).

    Two modes:

    * **In-process** (no ``endpoint``): wrap the evaluator as in-process tools and call
      :func:`hiagent.bench.run_on_robot` here. Used when the agent's and the benchmark's dependencies
      don't clash (e.g. ``reach``), and in tests.
    * **Remote** (``-p endpoint=http://host:port``): the agent runs in its own environment behind
      ``hiagent serve``; this process serves the evaluator over MCP with hiRobot's
      :func:`~hirobot.mcp.start_mcp` and ``POST``\\ s the episode. See :meth:`_rollout_remote` for the
      thread discipline the LIBERO EGL constraint forces.

    This glue is the only place hibench is imported; the ``hiagent`` core it reuses
    (:func:`run_on_robot`, ``hiagent serve``) pulls neither ``hibench`` nor, on the remote path,
    ``anthropic`` / the ``mcp`` client, so a bench environment with ``hiagent`` (no extras) +
    ``hirobot[mcp]`` is enough.
    """

    name = "hiagent"

    def __init__(self, act: Any = None, **options: Any) -> None:
        super().__init__(act, **options)
        self.options.setdefault("hiagent_version", __version__)

    def _config(self) -> dict[str, Any]:
        """The agent config from options: identity keys (agent/backend/prompt/settings/...), minus
        the version tag and the endpoint location."""
        drop = {"hiagent_version", "endpoint"}
        config = {k: v for k, v in self.options.items() if k not in drop}
        config.setdefault("agent", "rpent")
        return config

    def rollout(self, robot: Any, episode: Any) -> Any:
        endpoint = self.options.get("endpoint")
        if endpoint:
            return self._rollout_remote(robot, episode, endpoint)
        return self._rollout_in_process(robot, episode)

    def _rollout_in_process(self, robot: Any, episode: Any) -> Any:
        """Connect the evaluator, reset to the episode seed, run the agent here, disconnect."""
        from hibench.types import SelfReport

        from hiagent.run import new_handle

        handle = new_handle()
        wall = getattr(episode, "max_wall_s", None)
        robot.connect()
        try:
            robot.reset(episode.seed)
            result = run_on_robot(robot, episode.instruction,
                                  config=_with_episode_id(self._config(), episode),
                                  limits=Limits(wall_clock_s=wall) if wall else None, handle=handle)
            return _self_report(SelfReport, answer=result.answer, stop_reason=result.stop_reason,
                                summary=result.summary, usage=result.usage.to_dict(),
                                steps=result.steps, latency_s=result.latency_s,
                                cost_usd=result.cost_usd, tool_stats=result.tool_stats)
        finally:
            robot.disconnect()

    def _rollout_remote(self, robot: Any, episode: Any, endpoint: str) -> Any:
        """Run one episode against a remote ``hiagent serve``, running tool calls on this thread.

        Thread discipline (forced by LIBERO's EGL: step and render must run on the thread that
        created the env; hiBench measured garbage frames from any other thread, 2026-12-11). hiRobot's
        :class:`~hirobot.mcp.CallerThreadExecutor` and background :func:`~hirobot.mcp.start_mcp` own
        the queue and the affinity; this method only drives them in the right order:

        1. This rollout thread connects and resets the evaluator, then creates the
           ``CallerThreadExecutor`` here — it becomes the executor's owner thread, and hiRobot runs
           every robot call on it (and refuses to run one anywhere else).
        2. :func:`start_mcp` serves the evaluator over HTTP on a background thread, routing each tool
           call through the executor. ``tools`` omits ``episode``, so the agent gets no ``reset``.
           Image size/quality from the agent config are passed through, so frames are shrunk once,
           at the source (plan negotiation #3).
        3. The ``POST {endpoint}/episodes`` goes out on a *separate* thread; this thread meanwhile
           pumps the executor (``run_until(done)``), so robot calls run here while the POST blocks.
        4. When the POST returns (``done`` set) — or ``wall_clock_s`` elapses — a
           ``DELETE {endpoint}/episodes/<id>`` is the backstop cancel, then the server closes.
        5. The ``RunResult`` JSON becomes a ``SelfReport``; the evaluator remains the only judge.

        Mirrors hiBench's ``tests/test_remote_policy.py`` agent case and hiRobot's ``docs/mcp.md``
        "one server per episode" recipe.
        """
        import threading

        from hibench.types import SelfReport
        from hirobot.mcp import CallerThreadExecutor, start_mcp

        wall = getattr(episode, "max_wall_s", None)
        config = self._config()
        include_events = bool(self.options.get("return_events"))
        categories = list(config.get("categories", AGENT_TOOL_CATEGORIES))
        # Image knobs (if the run set them) travel to the MCP server so it shrinks frames at the source.
        img = {k: self.options[k] for k in ("image_max_side", "image_quality") if k in self.options}
        done = threading.Event()
        result: dict[str, Any] = {}

        robot.connect()
        try:
            robot.reset(episode.seed)
            executor = CallerThreadExecutor()  # owner = this (the simulator's) thread
            with start_mcp(robot, executor=executor, tools=categories, **img) as srv:
                threading.Thread(target=self._post_episode,
                                 args=(endpoint, srv.url, episode, config, include_events, done,
                                       result),
                                 daemon=True).start()
                # Robot calls run here, on the owner thread, until the POST thread signals done (or the
                # wall-clock budget runs out — run_until returns then and the backstop DELETE fires).
                executor.run_until(done, timeout=wall)
                self._delete_episode(endpoint, result.get("id"))
            if "error" in result:
                raise result["error"]
            # Read the evaluator's done state here, while still connected: disconnect() in the finally
            # below runs before we build the SelfReport, and a disconnected robot can't report done.
            robot_done = _robot_done(robot)
        finally:
            robot.disconnect()
        reply = result.get("reply", {})
        # Same normalization as the in-process path (run_on_robot): if the referee ended the episode
        # (robot done) and the agent neither finished nor was cancelled, the end outranks the agent
        # loop's own stop_reason, so report it as episode_over. Keeps both modes consistent.
        stop_reason = reply.get("stop_reason", "")
        if robot_done and stop_reason not in ("finished", "cancelled"):
            stop_reason = "episode_over"
        return _self_report(SelfReport, answer=reply.get("answer", ""),
                            stop_reason=stop_reason, summary=reply.get("summary"),
                            usage=reply.get("usage"), steps=reply.get("steps"),
                            latency_s=reply.get("latency_s"), cost_usd=reply.get("cost_usd"),
                            events=reply.get("events") if include_events else None,
                            tool_stats=reply.get("tool_stats"))

    @staticmethod
    def _post_episode(endpoint: str, mcp_url: str, episode: Any, config: Mapping[str, Any],
                      include_events: bool, done: Any, result: dict[str, Any]) -> None:
        """POST the episode and stash the reply; runs on its own thread so the executor keeps pumping.

        ``config`` is the identity config (agent/backend/prompt/settings/...) — the same options that
        define the run, so the serve side builds exactly the system hiBench recorded. ``done`` is set
        in the ``finally`` so the rollout thread's ``run_until(done)`` returns whether the POST
        succeeded or raised.
        """
        import json
        import urllib.request

        body = json.dumps({
            "mcp_url": mcp_url,
            "instruction": episode.instruction,
            "config": _with_episode_id(config, episode),
            "include_events": include_events,
            "episode": {"task": getattr(getattr(episode, "task", None), "task_id", None),
                        "trial": getattr(episode, "trial", None), "seed": episode.seed},
        }).encode()
        try:
            req = urllib.request.Request(endpoint.rstrip("/") + "/episodes", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as resp:
                result["reply"] = json.loads(resp.read())
                result["id"] = result["reply"].get("id")
        except Exception as exc:  # noqa: BLE001 - re-raised on the rollout thread
            result["error"] = exc
        finally:
            done.set()  # unblock the executor's run_until on the rollout thread

    @staticmethod
    def _delete_episode(endpoint: str, episode_id: str | None) -> None:
        """Backstop cancel of a server-side episode (best effort; the agent usually stops itself)."""
        if not episode_id:
            return
        import urllib.request

        try:
            req = urllib.request.Request(f"{endpoint.rstrip('/')}/episodes/{episode_id}",
                                         method="DELETE")
            with urllib.request.urlopen(req, timeout=10):
                pass
        except Exception:  # noqa: BLE001, S110 - best effort; the run is already over
            pass
