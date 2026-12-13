"""End-to-end tests for the gpt_as_policy agent (:mod:`hiagent.agents.gpt_as_policy`).

The ``echo`` backend plays the model and stub host tools play the MCP servers (a robot body and a
VLA that proposes action chunks), so the whole observe -> predict -> review -> send -> finish loop
runs offline. They prove the self-contained engine drives the agent to ``finish``, that a
``get_observation`` image flows into the later ``predict_actions`` ``camera:``/``image:`` reference,
and that the agent builds through its own ``build``.
"""
from __future__ import annotations

from hiagent.agents.gpt_as_policy import GptAsPolicyAgent, GptAsPolicyConfig, build
from hiagent.backends.model.base import Image, Text, ToolDef
from hiagent.backends.model.echo import EchoBackend
from hiagent.run import CodeTask, Limits, run
from hiagent.tools.base import HostTool
from hiagent.types import ActionSpec, EpisodeContext, Observation

PNG = b"\x89PNG\r\n\x1a\n"
SPEC = ActionSpec(size=2, low=(-1.0, -1.0), high=(1.0, 1.0), names=("dx", "dy"), description="move")


class _StubTool(HostTool):
    """A host tool that records its calls and returns a fixed response."""

    def __init__(self, name, parts, failed=False):
        self.definition = ToolDef(name=name, description=f"{name} tool",
                                  input_schema={"type": "object", "properties": {}})
        self._parts = parts
        self._failed = failed
        self.calls: list = []

    def call(self, arguments, observation):
        self.calls.append((arguments, observation))
        return list(self._parts), self._failed


class _PredictTool(HostTool):
    """A VLA tool whose ``image`` argument is a camera/image reference; it proposes an action chunk."""

    def __init__(self):
        self.definition = ToolDef(
            name="predict_actions", description="Propose an action chunk for an observation.",
            input_schema={"type": "object",
                          "properties": {"image": {"format": "image"}}})
        self.resolved: list = []

    def call(self, arguments, observation):
        from hiagent.tools.mcp import resolve_image
        ref = resolve_image(arguments["image"], observation)
        self.resolved.append(ref)
        return [Text('{"mode": "delta", "actions": [[0.1, 0.1]]}')], False


def _tools():
    describe = _StubTool("describe_robot", [Text('{"cameras":["front"],"action_mode":"delta"}')])
    observe = _StubTool("get_observation", [Text("scene"), Image(PNG, "image/png")])
    predict = _PredictTool()
    send = _StubTool("send_actions", [Text("executed 1 action")])
    return describe, observe, predict, send


def _script():
    """A responder walking describe -> observe -> predict(camera:front) -> send -> finish."""
    steps = [
        ("describe_robot", {}),
        ("get_observation", {}),
        ("predict_actions", {"image": "camera:front"}),
        ("send_actions", {"mode": "delta", "actions": [[0.1, 0.1]]}),
        ("finish", {"summary": "done", "outcome": "success"}),
    ]
    it = iter(steps)

    def responder(session):
        name, args = next(it)
        return session.new_call(name, args)

    return responder


def test_gpt_as_policy_episode_runs_observe_predict_review_send_finish():
    describe, observe, predict, send = _tools()
    agent = build(EchoBackend({"responder": _script()}))
    ctx = EpisodeContext(action_spec=SPEC, cameras=("front",))
    summary = agent.run_episode(ctx, bridge=None, limits=Limits(),
                                tools=[describe, observe, predict, send])
    assert summary["stop_reason"] == "finished"
    assert summary["agent"] == "gpt_as_policy"
    assert summary["answer"] == "done"
    assert summary["finish"] == {"summary": "done", "outcome": "success"}
    # every stub tool was reached: the full observe -> predict -> send loop ran
    assert describe.calls and observe.calls and predict.resolved and send.calls
    # the predict call resolved the live get_observation image, not an empty frame
    assert predict.resolved and predict.resolved[0].startswith("data:image/png;base64,")


class _Bridge:
    def observe(self):
        return Observation(instruction="pick up the cup")

    def done(self):
        return False


def test_run_drives_gpt_as_policy_with_a_bridge():
    describe, observe, predict, send = _tools()
    agent = build(EchoBackend({"responder": _script()}))
    ctx = EpisodeContext(action_spec=SPEC, cameras=("front",))
    task = CodeTask(context=ctx, bridge=_Bridge(), episode_id="ep1")
    result = run(task, agent=agent, backend="echo", tools=[describe, observe, predict, send])
    assert result.stop_reason == "finished"
    assert result.answer == "done"
    assert result.steps == 5  # four MCP calls plus finish


def test_build_returns_self_contained_engine():
    agent = build(EchoBackend({"responder": _script()}))
    assert isinstance(agent, GptAsPolicyAgent)
    assert isinstance(agent.config, GptAsPolicyConfig)
    assert "predict_actions" in agent.prompt


def _move_to_pose_tool():
    """A hiRobot move_to_pose stub: returns a ``reached`` receipt with an observation."""
    receipt = ('{"stopped": "reached", "reached": true, '
               '"errors": {"tcp": {"position_m": 0.004, "orientation_rad": 0.01}}, '
               '"elapsed_s": 1.0, "ticks": 20}')
    return _StubTool("move_to_pose", [Text(receipt)])


def _script_with_move():
    """A responder that reviews the VLA chunk and drives the reach with move_to_pose, not send_actions."""
    steps = [
        ("describe_robot", {}),
        ("get_observation", {}),
        ("predict_actions", {"image": "camera:front"}),
        ("move_to_pose", {"targets": {"tcp": [0.3, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0]}, "gripper": 0.0}),
        ("get_observation", {}),
        ("finish", {"summary": "reached the pose", "outcome": "success"}),
    ]
    it = iter(steps)

    def responder(session):
        name, args = next(it)
        return session.new_call(name, args)

    return responder


def test_gpt_as_policy_drives_a_reach_with_move_to_pose_when_offered():
    """When the robot serves move_to_pose, the recipe can drive a reach with it instead of send_actions."""
    describe, observe, predict, send = _tools()
    move = _move_to_pose_tool()
    agent = build(EchoBackend({"responder": _script_with_move()}))
    ctx = EpisodeContext(action_spec=SPEC, cameras=("front",))
    summary = agent.run_episode(ctx, bridge=None, limits=Limits(),
                                tools=[describe, observe, predict, send, move])
    assert summary["stop_reason"] == "finished"
    assert summary["answer"] == "reached the pose"
    # the reach went through move_to_pose; send_actions was not used on this path
    assert move.calls and not send.calls
    # the pose target reached the tool as arguments (discovered dynamically, not a declared tool)
    move_args, _ = move.calls[0]
    assert "targets" in move_args and "tcp" in move_args["targets"]
