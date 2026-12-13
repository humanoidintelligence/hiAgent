"""The ``shell_runs`` host tools: a shell and file read/write/edit, all confined to the workspace.

A ``shell_runs`` coding agent works in a persistent workspace: it runs shell commands and reads, writes
and edits files, and its scripts reach the robot and tools by importing the published clients (the
workspace is where a campaign's skills and memory live). These are the own-loop host tools the
harness provides so an open model can run ``shell_runs`` without a CLI of its own (harness-core section 5).

Every path is resolved and checked to stay inside the workspace root; ``shell`` runs with the
workspace as its working directory and HOME, a timeout, and an output cap. The confinement here is
a working-directory and path-prefix check, not a kernel sandbox; a tighter boundary (container or
Landlock) is a separate layer the caller can add.
"""
from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hiagent.backends.model.base import Part, Text, ToolDef
from hiagent.tools.base import HostTool
from hiagent.types import Observation


def _resolve(root: Path, name: Any) -> Path:
    """Resolve ``name`` under ``root`` and refuse anything that escapes it."""
    if not isinstance(name, str) or not name:
        raise ValueError("path must be a non-empty string")
    path = (root / name).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"path must stay inside the workspace ({root})")
    return path


class ShellTool(HostTool):
    """Run a shell command with the workspace as cwd/HOME, a timeout, and an output cap."""

    def __init__(self, root: Path, *, timeout_s: float = 60.0, max_output_chars: int = 20_000) -> None:
        self.root = Path(root).resolve()
        self.timeout_s = timeout_s
        self.max_output_chars = max_output_chars
        self.definition = ToolDef(
            name="shell",
            description=("Run a shell command in the workspace and get its combined output and exit "
                         "code. The working directory and HOME are the workspace."),
            input_schema={
                "type": "object", "additionalProperties": False, "required": ["command"],
                "properties": {"command": {"type": "string"},
                               "timeout_s": {"type": "number"}}})

    def call(self, arguments: Any, observation: Observation) -> tuple[list[Part], bool]:
        if not isinstance(arguments, Mapping) or not isinstance(arguments.get("command"), str):
            return [Text("shell: arguments must include a 'command' string")], True
        timeout = float(arguments.get("timeout_s") or self.timeout_s)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(self.root),
               "LANG": "C.UTF-8", "TMPDIR": str(self.root)}
        try:
            proc = subprocess.run(arguments["command"], shell=True, cwd=str(self.root), env=env,
                                  capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            return [Text(f"shell: command timed out after {timeout:.0f}s")], True
        output = (proc.stdout or "") + (proc.stderr or "")
        if len(output) > self.max_output_chars:
            output = output[:self.max_output_chars] + "\n[... output truncated]"
        report = f"exit {proc.returncode}\n{output}" if output else f"exit {proc.returncode} (no output)"
        return [Text(report)], proc.returncode != 0


class ReadFileTool(HostTool):
    """Read a text file from the workspace."""

    def __init__(self, root: Path, *, max_chars: int = 40_000) -> None:
        self.root = Path(root).resolve()
        self.max_chars = max_chars
        self.definition = ToolDef(
            name="read_file",
            description="Read a UTF-8 text file from the workspace and return its contents.",
            input_schema={"type": "object", "additionalProperties": False, "required": ["path"],
                          "properties": {"path": {"type": "string"}}})

    def call(self, arguments: Any, observation: Observation) -> tuple[list[Part], bool]:
        try:
            path = _resolve(self.root, (arguments or {}).get("path"))
            text = path.read_text(encoding="utf-8")
        except (ValueError, OSError) as exc:
            return [Text(f"read_file: {exc}")], True
        if len(text) > self.max_chars:
            text = text[:self.max_chars] + "\n[... file truncated]"
        return [Text(text)], False


class WriteFileTool(HostTool):
    """Write (create or overwrite) a text file in the workspace."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self.definition = ToolDef(
            name="write_file",
            description="Create or overwrite a UTF-8 text file in the workspace.",
            input_schema={"type": "object", "additionalProperties": False,
                          "required": ["path", "content"],
                          "properties": {"path": {"type": "string"}, "content": {"type": "string"}}})

    def call(self, arguments: Any, observation: Observation) -> tuple[list[Part], bool]:
        if not isinstance(arguments, Mapping) or not isinstance(arguments.get("content"), str):
            return [Text("write_file: arguments must include 'path' and 'content'")], True
        try:
            path = _resolve(self.root, arguments.get("path"))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(arguments["content"], encoding="utf-8")
        except (ValueError, OSError) as exc:
            return [Text(f"write_file: {exc}")], True
        return [Text(f"wrote {len(arguments['content'])} characters to {arguments['path']}")], False


class EditFileTool(HostTool):
    """Replace an exact substring in a workspace file (one occurrence)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self.definition = ToolDef(
            name="edit_file",
            description=("Replace the first exact occurrence of 'old' with 'new' in a workspace "
                         "file. 'old' must appear exactly once."),
            input_schema={"type": "object", "additionalProperties": False,
                          "required": ["path", "old", "new"],
                          "properties": {"path": {"type": "string"}, "old": {"type": "string"},
                                         "new": {"type": "string"}}})

    def call(self, arguments: Any, observation: Observation) -> tuple[list[Part], bool]:
        if not isinstance(arguments, Mapping) or not all(
                isinstance(arguments.get(k), str) for k in ("old", "new")):
            return [Text("edit_file: arguments must include 'path', 'old' and 'new' strings")], True
        try:
            path = _resolve(self.root, arguments.get("path"))
            text = path.read_text(encoding="utf-8")
        except (ValueError, OSError) as exc:
            return [Text(f"edit_file: {exc}")], True
        count = text.count(arguments["old"])
        if count != 1:
            return [Text(f"edit_file: 'old' must appear exactly once; it appears {count} times")], True
        path.write_text(text.replace(arguments["old"], arguments["new"], 1), encoding="utf-8")
        return [Text(f"edited {arguments['path']}")], False


__all__ = ("EditFileTool", "ReadFileTool", "ShellTool", "WriteFileTool")
