"""A desktop computer-use agent that drives DeskDive's MCP server.

DeskDive (https://github.com/lymvista/DeskDive, MIT OR Apache-2.0) is a desktop agent runtime
whose ``deskdive mcp`` command serves desktop tools over MCP on stdin/stdout. This agent is the
built-in tool-calling harness (:class:`~hiagent.agents.tool_calls.ToolCallsAgent`) with a
desktop prompt: the model calls ``desktop_observe`` for a screenshot and ``desktop_act`` for one
action at a time, and ``finish`` when done. The screenshot from ``desktop_observe`` is captured as
the current observation, the same way ``get_observation`` is for a robot.

DeskDive keeps the safety decisions on the desktop: a destructive action waits for a person to
click Confirm there, and moving the physical mouse pauses the session. Those outcomes reach the
model as tool results (``reviewing``, ``failed``, a refused call) and the prompt tells it to stop
rather than work around them.

Use it by path, no install needed::

    hiagent run --agent examples.desktop_cua.deskdive_agent:SPEC --backend claude \\
        --mcp-stdio "deskdive mcp --headless" --task "open the calculator"

The prompt (``prompt.txt`` beside this file) is hiAgent's own. A few of its rules (treat screen
content as data, use the latest screenshot, check results before reporting success) follow the
instructions DeskDive gives its own models; DeskDive is used under its Apache-2.0 option.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hiagent.agents import AgentSpec
from hiagent.backends.model.base import Text
from hiagent.tools.base import HostTool

#: The DeskDive tools this agent drives. The other tools the server offers (overlay and session
#: controls) are not needed for a task and are left to the person at the desktop.
TOOLS = ("desktop_observe", "desktop_act")

#: The tool whose image result is the current observation.
OBSERVATION_TOOL = "desktop_observe"

PROMPT = (Path(__file__).with_name("prompt.txt")).read_text()

ACT_TOOL = "desktop_act"

#: Sent to the model when it acts without a fresh look at the screen.
OBSERVE_FIRST = ("desktop_act refused by the host: call desktop_observe first. Every action needs "
                 "a screenshot taken after the previous action, and its envelope.")


def _observed(parts: Sequence[Any]) -> tuple[Any, Any]:
    """The ``observation_id`` and ``envelope`` in an observe result's JSON metadata text block."""
    for part in parts:
        text = getattr(part, "text", None)
        if not isinstance(text, str):
            continue
        try:
            meta = json.loads(text)
        except ValueError:
            continue
        if isinstance(meta, dict) and "observation_id" in meta:
            return meta["observation_id"], meta.get("envelope")
    return None, None


class _LookBeforeAct:
    """Hold ``desktop_act`` to the latest screenshot the model was actually given.

    DeskDive fences an action against the frame it captured last, and every action result carries
    that frame's id; so a model can copy the id from one action result into the next action and
    keep clicking without ever looking (it did, and mistyped a digit). Here each action needs a
    ``desktop_observe`` after the previous action, and its envelope's ``observation_id`` must be
    the one from that observe. A missing envelope is filled in with the observed one, so DeskDive's
    own check still applies. Refusals reach the model as failed tool results.
    """

    def __init__(self) -> None:
        self.observation_id: Any = None
        self.envelope: Any = None

    def wrap(self, tool: Any) -> Any:
        name = tool.definition.name
        if name == OBSERVATION_TOOL:
            return _Guarded(tool, self.after_observe)
        if name == ACT_TOOL:
            return _Guarded(tool, None, self.before_act)
        return tool

    def after_observe(self, parts: Sequence[Any], failed: bool) -> None:
        if not failed:
            self.observation_id, self.envelope = _observed(parts)

    def before_act(self, arguments: Any) -> tuple[Any, str | None]:
        """The arguments to send, or a refusal message."""
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                return arguments, None  # the MCP tool reports the bad JSON
        if not isinstance(arguments, dict):
            return arguments, None
        if self.observation_id is None:
            return arguments, OBSERVE_FIRST
        envelope = arguments.get("envelope")
        if envelope is None and isinstance(self.envelope, dict):
            arguments = {**arguments, "envelope": self.envelope}
        elif isinstance(envelope, dict) and envelope.get("observation_id") != self.observation_id:
            return arguments, (f"{OBSERVE_FIRST} The envelope has observation_id "
                               f"{envelope.get('observation_id')!r}; the latest screenshot you "
                               f"were given is {self.observation_id!r}.")
        self.observation_id = self.envelope = None  # this look is used up
        return arguments, None


class _Guarded(HostTool):
    """A host tool with a check before the call or a hook after it."""

    def __init__(self, tool: Any, after: Any = None, before: Any = None) -> None:
        self.tool, self.after, self.before = tool, after, before
        self.definition = tool.definition

    def call(self, arguments: Any, observation: Any) -> tuple[list[Any], bool]:
        if self.before is not None:
            arguments, refusal = self.before(arguments)
            if refusal is not None:
                return [Text(refusal)], True
        parts, failed = self.tool.call(arguments, observation)
        if self.after is not None:
            self.after(parts, failed)
        return parts, failed


def _build(backend: Any, prompt: str | None = None, config: Mapping[str, Any] | None = None,
           tools: Sequence[Any] = (), agent_id: str = "deskdive") -> Any:
    """The tool-calling harness with the desktop prompt, observing through ``desktop_observe``."""
    from hiagent.agents.tool_calls import ToolCallsAgent, ToolCallsConfig

    class DeskDiveAgent(ToolCallsAgent):
        """Give the model only :data:`TOOLS`, whatever else the server offers.

        ``session_resume`` in particular stays with the person at the desktop: a session paused by
        their mouse or keyboard must not be resumed by the model.
        """

        def run_episode(self, context: Any, bridge: Any = None, *, limits: Any = None,
                        cancel: Any = None, workspace: Any = None,
                        tools: Sequence[Any] = ()) -> dict[str, Any]:
            guard = _LookBeforeAct()  # per episode: a new episode starts unobserved
            kept = [guard.wrap(t) for t in tools if t.definition.name in TOOLS]
            return super().run_episode(context, bridge, limits=limits, cancel=cancel,
                                       workspace=workspace, tools=kept)

    del tools  # supplied to hiagent.run.run(...), not bound at build time
    return DeskDiveAgent(backend, prompt or PROMPT, ToolCallsConfig.from_mapping(config or {}),
                         agent_id=agent_id, observation_tool=OBSERVATION_TOOL)


SPEC = AgentSpec(
    name="deskdive",
    build=_build,
    backends=("api", "claude", "codex", "echo"),
    description="desktop computer-use agent over DeskDive's stdio MCP server",
    wired=True,
    tools=TOOLS,
)
