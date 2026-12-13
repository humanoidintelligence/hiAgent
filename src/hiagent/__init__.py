"""hiAgent: A framework for defining and optimizing agent workflows.

An agent is a tool selection plus a prompt on a shared harness: ``tool_calls`` and ``rpent`` drive
a robot over MCP tools, ``code_writes`` runs Python cells, ``shell_runs`` drives a shell workspace.
Each runs on a backend (``claude``, ``codex``, ``api``, ``echo``). See :mod:`hiagent.agents` for the
registry and :mod:`hiagent.run` for the entry point.
"""

__version__ = "0.0.1"
