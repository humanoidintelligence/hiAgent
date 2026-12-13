"""Python-level guards for the cell namespace: an import allowlist and a workspace-confined ``open``.

These give cells clear errors when they reach for something outside the sandbox; they are *not* the
security boundary (that is Landlock + seccomp, see :mod:`hiagent.sandbox.confine`). The worker builds
its cell ``__builtins__`` from :func:`cell_builtins`.
"""
from __future__ import annotations

import builtins
import os
from pathlib import Path

#: Modules a cell may import. The robot and tools arrive as the injected ``robot`` proxy, not as
#: imports, so no client package needs to be on this list.
ALLOWED_MODULES = frozenset({
    "math", "cmath", "json", "re", "itertools", "functools", "collections", "statistics", "random",
    "dataclasses", "typing", "copy", "time", "heapq", "bisect", "operator", "string", "textwrap",
    "fractions", "decimal", "enum", "pprint", "colorsys", "abc", "numbers", "contextlib", "datetime",
    "numpy",
})


class SandboxError(ImportError):
    pass


def guarded_import(real_import):
    def _import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".")[0]
        if level != 0 or top not in ALLOWED_MODULES:
            raise SandboxError(
                f"import of {name!r} is not available in cells; available: "
                + ", ".join(sorted(ALLOWED_MODULES)))
        return real_import(name, globals, locals, fromlist, level)

    return _import


def guarded_open(workspace: Path, real_open):
    root = workspace.resolve()

    def _open(file, mode="r", *args, **kwargs):
        if isinstance(file, int):
            raise PermissionError("cells may open files only by name, inside the workspace")
        path = (root / os.fspath(file)).resolve()
        if path != root and root not in path.parents:
            raise PermissionError(f"cells may only open files inside the workspace ({root})")
        return real_open(path, mode, *args, **kwargs)

    return _open


def cell_builtins(workspace: Path) -> dict:
    """A builtins mapping for the cell namespace: guarded import/open, no exit/input/help-by-default."""
    out = dict(vars(builtins))
    out["__import__"] = guarded_import(builtins.__import__)
    out["open"] = guarded_open(workspace, builtins.open)
    for name in ("exit", "quit", "breakpoint", "input", "copyright", "credits", "license"):
        out.pop(name, None)
    return out


__all__ = ("ALLOWED_MODULES", "SandboxError", "cell_builtins", "guarded_import", "guarded_open")
