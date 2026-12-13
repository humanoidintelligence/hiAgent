"""The ``python`` host tool: run one Python cell in the confined kernel (used by ``code_writes``).

The model calls ``python`` with a ``code`` string; the cell runs in the persistent kernel
(:class:`hiagent.sandbox.host.Kernel`), reaching the robot and tools through the ``robot`` proxy,
and the tool returns the cell's captured output plus a short status line. A cell that raises is not
an error of the tool: the traceback is returned as text so the model can read and recover from it,
exactly as a person would at a REPL. The tool reports failure only when the harness itself could
not run the cell (the kernel died and could not restart).
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hiagent.backends.model.base import Part, Text, ToolDef
from hiagent.sandbox.host import Kernel
from hiagent.tools.base import HostTool
from hiagent.types import Observation


class PythonCellTool(HostTool):
    """Wrap a :class:`~hiagent.sandbox.host.Kernel` as a ``python`` cell tool for the tool loop."""

    def __init__(self, kernel: Kernel, *, max_output_chars: int = 20_000) -> None:
        self.kernel = kernel
        self.max_output_chars = max_output_chars
        self.definition = ToolDef(
            name="python",
            description=(
                "Run one Python cell in a persistent sandbox and get its captured output. Variables "
                "persist between cells. Reach the robot and tools through the 'robot' object, e.g. "
                "`r = robot.detect('cup')`. You may import a limited set of standard modules "
                "(numpy, math, json, ...). Files may be opened only inside the workspace. A cell "
                "that raises returns its traceback as text; read it and try again."),
            input_schema={
                "type": "object", "additionalProperties": False, "required": ["code"],
                "properties": {"code": {"type": "string"}}})

    def call(self, arguments: Any, observation: Observation) -> tuple[list[Part], bool]:
        if not isinstance(arguments, Mapping) or not isinstance(arguments.get("code"), str):
            return [Text("python: arguments must include a 'code' string")], True
        result = self.kernel.run(arguments["code"])
        report = self._format(result)
        # Only a lost worker with no result is a tool failure; a cell error is normal output.
        failed = result.error is not None and result.restarted and not result.output
        return [Text(report)], failed

    def _format(self, result: Any) -> str:
        parts: list[str] = []
        output = result.output or ""
        if len(output) > self.max_output_chars:
            head = self.max_output_chars - 60
            output = output[:head] + f"\n[... {len(result.output) - head} more characters dropped]"
        parts.append(output if output else "(no output)")
        if result.error:
            parts.append(f"\nError:\n{result.error}")
        flags = []
        if result.stopped:
            flags.append("the episode ended during this cell")
        if result.restarted:
            flags.append("the sandbox was restarted: earlier variables are lost")
        if flags:
            parts.append("\n[" + "; ".join(flags) + "]")
        return "".join(parts)


__all__ = ("PythonCellTool",)
