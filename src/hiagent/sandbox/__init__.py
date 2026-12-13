"""A restricted Python cell runtime for ``code_writes`` agents.

The model writes a Python *cell* each turn; the cell runs in a persistent namespace in a separate,
confined process and reaches the robot and tools through a ``robot`` proxy whose calls are
forwarded to the host (:class:`~hiagent.run.Bridge`). This mirrors HexaShell's ``kernel/`` but is
self-contained: it carries no robot client, and the proxy's calls mean whatever the bridge makes
them mean.

Confinement is best-effort and self-reporting (:func:`hiagent.sandbox.confine.confine`): on a Linux
kernel with Landlock and seccomp the cell cannot read outside the workspace or open a socket; on a
kernel without them it degrades to a subprocess with resource limits and guarded ``__import__`` /
``open``, and :attr:`Kernel.sandbox_note` says which layer actually applied. The guards are not the
boundary when the kernel features are missing; the note tells the caller so.
"""
from __future__ import annotations

from hiagent.sandbox.host import CellResult, Kernel

__all__ = ("CellResult", "Kernel")
