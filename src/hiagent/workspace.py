"""The workspace: one directory per run, the one piece of state hiAgent keeps.

Every run has a workspace with a fixed layout::

    workspace/
      TASK.md            the task and success criteria (the caller writes it)
      AGENTS.md          the agent's instructions (a file form of the prompt)
      skills/            reusable code and skill docs      <- kept across episodes
      memory/            facts and attempt records         <- kept across episodes
      runs/<episode>/    this episode's logs, images, results

``skills/`` and ``memory/`` persist across episodes (a *campaign*); ``runs/`` is per episode.
A plain tool-call agent can use a throwaway workspace; the code-driven agents (``code_writes``,
``shell_runs``) use a persistent one. This module only manages the directory and its files — it
never runs a model or a tool.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

_W = TypeVar("_W", bound="Workspace")

TASK_FILE = "TASK.md"
AGENTS_FILE = "AGENTS.md"
SKILLS_DIR = "skills"
MEMORY_DIR = "memory"
RUNS_DIR = "runs"
_PERSISTENT = (SKILLS_DIR, MEMORY_DIR)
_SUBDIRS = (SKILLS_DIR, MEMORY_DIR, RUNS_DIR)


@dataclass
class Workspace:
    """A run's working directory.

    Create one with :meth:`create` (persistent) or :meth:`temporary` (throwaway). The
    layout is created on construction; ``skills/`` and ``memory/`` are left intact if they already
    exist so a later run in the same directory continues the campaign.
    """

    root: Path
    _temp: bool = False

    @classmethod
    def create(cls, root: str | Path, *, task: str | None = None,
               agents: str | None = None) -> Workspace:
        """Open (creating if needed) a persistent workspace at ``root``."""
        ws = cls(Path(root).expanduser().resolve())
        ws._ensure_layout()
        if task is not None:
            ws.write_task(task)
        if agents is not None:
            ws.write_agents(agents)
        return ws

    @classmethod
    def temporary(cls, *, task: str | None = None, agents: str | None = None,
                  prefix: str = "hiagent-ws-") -> Workspace:
        """A throwaway workspace in a temp directory; :meth:`cleanup` removes it."""
        root = Path(tempfile.mkdtemp(prefix=prefix))
        ws = cls(root, _temp=True)
        ws._ensure_layout()
        if task is not None:
            ws.write_task(task)
        if agents is not None:
            ws.write_agents(agents)
        return ws

    def _ensure_layout(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for name in _SUBDIRS:
            (self.root / name).mkdir(exist_ok=True)

    # Files the caller and agent read/write.

    def write_task(self, text: str) -> None:
        (self.root / TASK_FILE).write_text(text, encoding="utf-8")

    def write_agents(self, text: str) -> None:
        (self.root / AGENTS_FILE).write_text(text, encoding="utf-8")

    def read_task(self) -> str:
        path = self.root / TASK_FILE
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def read_agents(self) -> str:
        path = self.root / AGENTS_FILE
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    @property
    def skills_dir(self) -> Path:
        return self.root / SKILLS_DIR

    @property
    def memory_dir(self) -> Path:
        return self.root / MEMORY_DIR

    def run_dir(self, episode: str) -> Path:
        """Per-episode directory under ``runs/``, created on first use."""
        if "/" in episode or "\\" in episode or episode in ("", ".", ".."):
            raise ValueError(f"invalid episode id {episode!r}")
        path = self.root / RUNS_DIR / episode
        path.mkdir(parents=True, exist_ok=True)
        return path

    def list_runs(self) -> list[str]:
        runs = self.root / RUNS_DIR
        return sorted(p.name for p in runs.iterdir() if p.is_dir()) if runs.is_dir() else []

    def write_result(self, episode: str, result: Mapping[str, Any]) -> Path:
        """Write ``runs/<episode>/result.json`` and return its path."""
        path = self.run_dir(episode) / "result.json"
        path.write_text(json.dumps(dict(result), indent=2), encoding="utf-8")
        return path

    def has_campaign_state(self) -> bool:
        """Whether ``skills/`` or ``memory/`` holds anything from an earlier run."""
        return any(any((self.root / name).iterdir()) for name in _PERSISTENT
                   if (self.root / name).is_dir())

    def cleanup(self) -> None:
        """Remove the directory. Only acts on a temporary workspace; a no-op otherwise."""
        if self._temp and self.root.is_dir():
            shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self: _W) -> _W:  # noqa: PYI019 (Self needs py311; target is py39)
        return self

    def __exit__(self, *exc: object) -> None:
        self.cleanup()


__all__ = ("AGENTS_FILE", "MEMORY_DIR", "RUNS_DIR", "SKILLS_DIR", "TASK_FILE", "Workspace")
