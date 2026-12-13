"""The agent registry: every agent hiAgent hosts.

An agent is a prompt and a tool selection on a shared harness. The README sketches a loose A/B/C
grouping (call one tool at a time / write a Python cell / drive a shell workspace) to help the
reader, but that grouping is prose only: nothing in the code keys off it, and a new agent needs no
category. Agents dispatch by capability (whether they expose ``run_episode``; see
:mod:`hiagent.run`).

The machinery (:class:`AgentSpec`, :func:`register`, :func:`build_agent`, …) lives in
:mod:`hiagent.agents._registry`; importing *this* module runs the registrations below, so
``import hiagent.agents`` is what wires every agent up.

Each agent is a self-contained folder under this package (``tool_calls/``, ``code_writes/``,
``shell_runs/``, ``rpent/``, ``cap_x/``, ``gpt_as_policy/``): the implementation ``agent_<name>.py``
and its default prompt
``prompt_<name>.txt`` live together. Builders are lazy (imported on first use) so importing this
module stays cheap and free of the optional model/MCP dependencies.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hiagent.agents._registry import (
    AgentSpec,
    Builder,
    build_agent,
    check_tools,
    get_agent,
    list_agents,
    missing_tools,
    register,
)

#: The hiRobot MCP tools every robot-driving agent needs: read the body, observe, act.
ROBOT_TOOLS = ("describe_robot", "get_observation", "send_actions")


def _build_tool_calls(backend: Any, prompt: str | None = None,
                      config: Mapping[str, Any] | None = None,
                      tools: Sequence[Any] = (), agent_id: str = "tool_calls") -> Any:
    from hiagent.agents.tool_calls import build
    return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id)


register(AgentSpec(
    name="tool_calls", build=_build_tool_calls,
    backends=("api", "claude", "codex", "echo"),
    description="the model drives a robot by calling MCP tools one at a time (general default prompt)",
    wired=True,
    tools=(),
))


def _build_code_writes(backend: Any, prompt: str | None = None, config: Mapping[str, Any] | None = None,
                       tools: Sequence[Any] = (), agent_id: str = "code_writes") -> Any:
    from hiagent.agents.code_writes import CodeWritesAgent, CodeWritesConfig
    return CodeWritesAgent(backend, prompt=prompt, config=CodeWritesConfig.from_mapping(config or {}),
                           agent_id=agent_id)


register(AgentSpec(
    name="code_writes", build=_build_code_writes, backends=("api", "claude", "codex", "echo"),
    description="the model writes Python cells that call the robot/tools (confined kernel)",
    wired=True,
    tools=ROBOT_TOOLS, tools_via="bridge",
))


def _build_shell_runs(backend: Any, prompt: str | None = None,
                      config: Mapping[str, Any] | None = None, tools: Sequence[Any] = (),
                      agent_id: str = "shell_runs", spawn_runner: Any = None) -> Any:
    from hiagent.agents.shell_runs import ShellRunsAgent, ShellRunsConfig
    return ShellRunsAgent(backend, prompt=prompt,
                          config=ShellRunsConfig.from_mapping(config or {}),
                          agent_id=agent_id, spawn_runner=spawn_runner)


register(AgentSpec(
    name="shell_runs", build=_build_shell_runs,
    backends=("api", "claude", "codex", "echo"),
    description="the model works in a persistent workspace with shell/file host tools",
    wired=True,
    tools=(), tools_via="bridge",
))


# RPent is a native agent: RPent's discover-first recipe on hiAgent's own engine (backend + MCP),
# not a wrapped subprocess (DESIGN.md section 9). It is the worked example every other agent follows.
def _build_rpent(backend: Any, prompt: str | None = None, config: Mapping[str, Any] | None = None,
                 tools: Sequence[Any] = (), agent_id: str = "rpent") -> Any:
    from hiagent.agents.rpent import build
    return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id)


register(AgentSpec(
    name="rpent", build=_build_rpent,
    backends=("api", "claude", "codex", "echo"),
    description="RPent's discover-first recipe, native over hiRobot/hiTool MCP (self-contained engine)",
    wired=True,
    tools=ROBOT_TOOLS,
))


# CaP-X is a native agent: the base Code-as-Policies recipe on hiAgent's own code_writes engine
# (a copied confined-kernel cell loop, not a shared import; DESIGN.md section 9). Agent0's vision
# diff / skill distillation / ensemble are deferred.
def _build_cap_x(backend: Any, prompt: str | None = None, config: Mapping[str, Any] | None = None,
                 tools: Sequence[Any] = (), agent_id: str = "cap_x") -> Any:
    from hiagent.agents.cap_x import build
    return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id)


register(AgentSpec(
    name="cap_x", build=_build_cap_x,
    backends=("api", "claude", "codex", "echo"),
    description="Code-as-Policies: the model writes Python cells that compose robot/perception primitives",
    wired=True,
    tools=ROBOT_TOOLS, tools_via="bridge",
))


# gpt_as_policy is a native agent: a closed loop where the model vets an action chunk a VLA proposes
# (observe -> predict_actions -> review -> send_actions), native over hiRobot/hiVLA MCP on a copied
# tool-call engine (not a shared import; DESIGN.md section 9).
def _build_gpt_as_policy(backend: Any, prompt: str | None = None,
                         config: Mapping[str, Any] | None = None, tools: Sequence[Any] = (),
                         agent_id: str = "gpt_as_policy") -> Any:
    from hiagent.agents.gpt_as_policy import build
    return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id)


register(AgentSpec(
    name="gpt_as_policy", build=_build_gpt_as_policy,
    backends=("api", "claude", "codex", "echo"),
    description="the model vets action chunks a VLA proposes over hiVLA MCP, executing via hiRobot",
    wired=True,
    tools=(*ROBOT_TOOLS, "predict_actions"),
))


# --- Ported external robot-use recipes, each a self-contained copy of one engine (DESIGN.md section 9).
# Three cell-engine recipes (the PyRUA-Lean -> HexaShell -> Fast-RUA lineage) share hiAgent's cell shape
# with cap_x; their tools come from the cells they write, so the builder accepts-then-forwards `tools`.

def _build_pyrua_lean(backend: Any, prompt: str | None = None, config: Mapping[str, Any] | None = None,
                      tools: Sequence[Any] = (), agent_id: str = "pyrua_lean") -> Any:
    from hiagent.agents.pyrua_lean import build
    return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id)


register(AgentSpec(
    name="pyrua_lean", build=_build_pyrua_lean, backends=("api", "claude", "codex", "echo"),
    description="PyRUA-Lean's program-as-policy: the model composes robot/perception primitives into one Python cell per step",
    wired=True,
    tools=ROBOT_TOOLS, tools_via="bridge",
))


def _build_hexashell(backend: Any, prompt: str | None = None, config: Mapping[str, Any] | None = None,
                     tools: Sequence[Any] = (), agent_id: str = "hexashell") -> Any:
    from hiagent.agents.hexashell import build
    return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id)


register(AgentSpec(
    name="hexashell", build=_build_hexashell, backends=("api", "claude", "codex", "echo"),
    description="HexaShell's cell recipe: the model writes Python cells that work a robot object (confined kernel)",
    wired=True,
    tools=ROBOT_TOOLS, tools_via="bridge",
))


def _build_fast_rua(backend: Any, prompt: str | None = None, config: Mapping[str, Any] | None = None,
                    tools: Sequence[Any] = (), agent_id: str = "fast_rua") -> Any:
    from hiagent.agents.fast_rua import build
    return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id)


register(AgentSpec(
    name="fast_rua", build=_build_fast_rua, backends=("api", "claude", "codex", "echo"),
    description="Fast-RUA's cell recipe (HexaShell-lineage): the model composes robot/perception primitives in Python cells",
    wired=True,
    tools=ROBOT_TOOLS, tools_via="bridge",
))


# Two tool-call recipes that run end-to-end offline (rpent shape).
def _build_uni_robot_agent(backend: Any, prompt: str | None = None, config: Mapping[str, Any] | None = None,
                           tools: Sequence[Any] = (), agent_id: str = "uni_robot_agent") -> Any:
    from hiagent.agents.uni_robot_agent import build
    return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id)


register(AgentSpec(
    name="uni_robot_agent", build=_build_uni_robot_agent, backends=("api", "claude", "codex", "echo"),
    description="uni-robot-agent's Clean baseline: the model drives a robot with a small MCP tool set, discover-first",
    wired=True,
    tools=(*ROBOT_TOOLS, "hold"),
))


# RoboHarness is the shell/workspace shape (shell_runs engine); its builder also forwards spawn_runner.
def _build_roboharness(backend: Any, prompt: str | None = None, config: Mapping[str, Any] | None = None,
                       tools: Sequence[Any] = (), agent_id: str = "roboharness",
                       spawn_runner: Any = None) -> Any:
    from hiagent.agents.roboharness import build
    return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id,
                 spawn_runner=spawn_runner)


register(AgentSpec(
    name="roboharness", build=_build_roboharness, backends=("api", "claude", "codex", "echo"),
    description="RoboHarness's \"robot is a coding project\" recipe: the model reads/edits/writes tools in a persistent workspace",
    wired=True,
    tools=(), tools_via="bridge",
))


# Two tool-call recipes registered as stubs (wired=False): the engine+prompt run offline, but a real
# run is blocked by hi-stack gaps (perception servers, depth), and for zetta the in-execution critic
# that defines it needs an engine hook hiAgent does not have yet. (move_to_pose is no longer a
# blocker: the prompts drive it discover-first when hiRobot serves it on a cartesian robot, and fall
# back to per-tick send_actions otherwise — nothing is required of the registry.)
def _build_openeta(backend: Any, prompt: str | None = None, config: Mapping[str, Any] | None = None,
                   tools: Sequence[Any] = (), agent_id: str = "openeta") -> Any:
    from hiagent.agents.openeta import build
    return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id)


# openeta's prompt already speaks the hiRobot/hiTool discover-first vocabulary (it names only
# describe_robot / get_observation / send_actions and generic perception tools), and its engine is
# rpent's, so it runs end to end through hiagent.bench.run_on_robot on an in-process robot exactly as
# rpent does (tests/test_bench.py). LIBERO uses cartesian_delta via send_actions; where a robot
# serves move_to_pose (a cartesian action mode), the prompt drives it discover-first instead. Richer
# perception (external servers, depth) is a later phase.
register(AgentSpec(
    name="openeta", build=_build_openeta, backends=("api", "claude", "codex", "echo"),
    description="OpenETA stage-2's discover-first recipe, native over hiRobot/hiTool MCP (self-contained engine)",
    wired=True,
    tools=ROBOT_TOOLS,
))


def _build_roborsi(backend: Any, prompt: str | None = None, config: Mapping[str, Any] | None = None,
                   tools: Sequence[Any] = (), agent_id: str = "roborsi") -> Any:
    from hiagent.agents.roborsi import build
    return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id)


register(AgentSpec(
    name="roborsi", build=_build_roborsi, backends=("api", "claude", "codex", "echo"),
    description="SenseNova-RoboRSI's discover-first recipe, native over hiRobot/hiTool MCP (RSI is a campaign/training process)",
    wired=False,
    tools=ROBOT_TOOLS,
))


def _build_zetta(backend: Any, prompt: str | None = None, config: Mapping[str, Any] | None = None,
                 tools: Sequence[Any] = (), agent_id: str = "zetta") -> Any:
    from hiagent.agents.zetta import build
    return build(backend, prompt=prompt, config=config, tools=tools, agent_id=agent_id)


register(AgentSpec(
    name="zetta", build=_build_zetta, backends=("api", "claude", "codex", "echo"),
    description="Zetta-Embodiment's base discover-first recipe (RPent-lineage); in-execution critic/evolution layer not yet reproduced",
    wired=False,
    tools=ROBOT_TOOLS,
))


__all__ = (
    "ROBOT_TOOLS",
    "AgentSpec",
    "Builder",
    "build_agent",
    "check_tools",
    "get_agent",
    "list_agents",
    "missing_tools",
    "register",
)
