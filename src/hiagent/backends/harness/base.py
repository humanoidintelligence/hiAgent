"""The harness-runtime interface: one call that runs a whole episode.

A model runtime (:mod:`hiagent.backends.model`) exposes a turn-at-a-time ``Session`` that hiAgent
drives with its own loop. A *harness* runtime is the opposite shape: an external agent CLI that owns
the loop. hiAgent hands it the task, the tools (over MCP) and the workspace once, the CLI runs to
completion on its own, and a single result comes back. That is why a harness does not use
:mod:`hiagent.agents._loop`.

Nothing implements this yet. The interface is sketched here so the two runtime kinds sit side by
side under :mod:`hiagent.backends`; a concrete adapter (e.g. ``claude_code`` over the Agent SDK or a
headless subprocess) is written when one is scheduled. Several things are deliberately left open
until then:

* ``RunResult`` — a shared episode-result type (outcome, summary, usage, transcript handle). It is
  not defined yet; a harness adapter and :mod:`hiagent.run` will agree on it when the first one lands.
* Confinement — :mod:`hiagent.sandbox` confines hiAgent's own cell worker; it does not reach inside
  an external CLI subprocess. A harness's isolation comes from a container or the CLI's own sandbox,
  a separate layer not modelled here.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

# A harness runs an episode to completion and returns a result. The result type is shared with
# hiagent.run and is not defined yet (see the module docstring); typed as Any until the first
# concrete harness fixes its shape.
RunResult = Any


class Harness(ABC):
    """An external agent CLI that runs a whole episode on its own loop.

    Implementations adapt one CLI (Claude Code, Codex CLI, dsh, …). This is a placeholder interface:
    no adapter is wired yet, and the signature may gain parameters (limits, cancellation, streaming)
    when a real one is built.
    """

    @abstractmethod
    def solve(self, task: Any, tools: Any, workspace: Path) -> RunResult:
        """Run ``task`` to completion in ``workspace`` with ``tools`` (over MCP), return the result.

        Unlike a model runtime, the harness owns the loop: this returns once the external CLI has
        finished the whole episode, not after a single turn.
        """
        raise NotImplementedError
