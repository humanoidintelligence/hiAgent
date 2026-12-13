"""A minimal custom agent, registered without editing hiAgent.

This is the smallest thing a user writes in their *own* package: one
:class:`~hiagent.agents.AgentSpec` that reuses a built-in builder with a custom prompt. hiAgent
reaches it two ways, no fork required (see ``get_agent`` in
``src/hiagent/agents/_registry.py``):

- **By path**: ``--agent examples.custom_agent_eval.my_agent:SPEC`` (or
  ``-p agent=examples.custom_agent_eval.my_agent:SPEC`` to hiBench). Any ``pkg.module:object`` that
  resolves to an ``AgentSpec`` (or a zero-arg callable returning one) works.
- **By entry point**: declare it in your package's ``pyproject.toml`` so it shows up by name::

      [project.entry-points."hiagent.agents"]
      my_agent = "examples.custom_agent_eval.my_agent:SPEC"

  then ``--agent my_agent`` / ``hiagent agents --all``. A built-in name always wins; an external
  agent may not shadow one.

``SPEC`` below reuses the built-in ``tool_calls`` builder (the model calls one MCP tool at a time)
with a custom system prompt. To write a genuinely new agent instead, give ``build`` your own
function that returns an object exposing ``run_episode(context, bridge=None, *, limits, cancel,
workspace, tools)`` — see ``docs/custom-agent.md``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hiagent.agents import AgentSpec

#: The custom instruction the model gets. Change this (or the tools you pass) and the run's
#: ``config_hash`` changes with it — hiBench then treats it as a different spec (see
#: ``src/hiagent/runspec.py``).
PROMPT = (
    "You control a robot by calling the provided MCP tools one at a time. "
    "First describe the robot and observe, then act toward the task, and finish when done."
)


def _build(backend: Any, prompt: str | None = None, config: Mapping[str, Any] | None = None,
           tools: Sequence[Any] = (), agent_id: str = "my_agent") -> Any:
    """Reuse the built-in tool-calling harness; default to our prompt when the caller gives none."""
    from hiagent.agents.tool_calls import build
    return build(backend, prompt=prompt or PROMPT, config=config, tools=tools, agent_id=agent_id)


SPEC = AgentSpec(
    name="my_agent",
    build=_build,
    backends=("api", "claude", "codex", "echo"),
    description="example custom agent: tool-calling harness with a custom prompt",
    wired=True,
    tools=(),
)
