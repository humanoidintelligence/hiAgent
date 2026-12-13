"""Sim end-to-end: drive tool-call agents on a simulated UR5e over a real MCP server.

Unlike ``test_bench.py`` (in-process toy driver, no MCP), this starts hiRobot's streamable-HTTP MCP
server on a MuJoCo UR5e with the ``mink_ik`` layer and connects hiAgent's own ``connect_mcp`` client
to it, so the whole transport + discovery + tool-call path runs against a physics sim. Each agent
plays a short non-grasp episode: discover the body, observe, drive one reachable ``move_to_pose``
(discovered at runtime, never declared), observe again, finish. Judged by the receipt's ``reached``
flag, not by comparing residuals.

Heavy and optional. Skipped unless the sim extras (``mujoco`` + ``mink``), hibench/hirobot, the
hiRobot sim config, and the cached UR5e assets are all present. Point ``HIROBOT_SIM_CONFIG`` at the
``ur5e_mink_ik_sim.yaml`` to override the default path. No real model (echo backend with a scripted
responder); no hardware.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")
pytest.importorskip("hibench")
pytest.importorskip("hirobot")

os.environ.setdefault("MUJOCO_GL", "egl")

from hirobot import make_robot
from hirobot.mcp.server import start_mcp

from hiagent.backends.model.echo import EchoSession
from hiagent.serve import build_and_run
from hiagent.tools.mcp import connect_mcp


def _default_config() -> str:
    """The UR5e sim config ships in the hiRobot repo's ``examples/mcp/``. With an editable
    hirobot (``<repo>/src/hirobot``) it sits two levels up; otherwise set HIROBOT_SIM_CONFIG."""
    import hirobot

    repo = Path(hirobot.__file__).resolve().parents[2]
    return str(repo / "examples" / "mcp" / "ur5e_mink_ik_sim.yaml")


def _sim_config() -> str:
    path = os.environ.get("HIROBOT_SIM_CONFIG") or _default_config()
    if not Path(path).is_file():
        pytest.skip(f"sim config not found: {path} (set HIROBOT_SIM_CONFIG)")
    return path


# The tcp's rest pose in this config; a reachable target is the same pose lifted 2 cm in z.
_REACH_TARGET = [0.134, -0.492, 0.508, 0.0, 1.0, 0.0, 0.0]


def _episode_steps():
    """discover -> observe -> move_to_pose(reachable) -> observe -> finish."""
    return [
        ("describe_robot", {}),
        ("get_observation", {"images": False}),
        ("move_to_pose", {"targets": {"tcp": _REACH_TARGET}}),
        ("get_observation", {"images": False}),
        ("finish", {"summary": "reached the lifted pose", "outcome": "success"}),
    ]


def _run_sim_episode(agent: str):
    try:
        robot = make_robot(_sim_config())
    except FileNotFoundError as exc:  # UR5e assets not fetched
        pytest.skip(f"sim assets missing: {exc}")
    robot.connect()
    try:
        with start_mcp(robot, tools=["observe", "act"]) as handle:
            client, host = connect_mcp(handle.url)
            try:
                names = {t.definition.name for t in host}
                assert "move_to_pose" in names, "mink_ik robot should serve move_to_pose"
                it = iter(_episode_steps())

                def responder(session: EchoSession):
                    name, args = next(it)
                    return session.new_call(name, args)

                return build_and_run(
                    host, "lift the arm 2 cm",
                    config={"agent": agent, "backend": "echo",
                            "backend_options": {"responder": responder}, "episode_id": "sim"},
                    cameras=[c.name for c in robot.embodiment.cameras])
            finally:
                client.close()
    finally:
        robot.disconnect()


@pytest.mark.parametrize("agent", ["rpent", "openeta", "uni_robot_agent"])
def test_tool_call_agent_runs_a_sim_episode(agent):
    result = _run_sim_episode(agent)
    assert result.stop_reason == "finished"
    assert result.answer == "reached the lifted pose"
    assert result.steps == 5
