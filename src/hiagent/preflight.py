"""``hiagent preflight``: check whether hiAgent can run here, without changing anything.

This answers one question — *is hiAgent ready to run on this machine, and if not, what is
missing?* — and only reads: it installs nothing, downloads nothing, writes no files, and never
prints a key or token value (a credential check reports only *set* / *not set*). hiAgent has no
assets of its own to install: robot drivers are ``hirobot setup``'s job and model weights / GPU are
``hivla setup``'s, so there is deliberately no install mode here (``mode`` is always ``"check"``).

Checks (all read-only):

* optional dependencies — is the SDK for an extra importable (``anthropic``, ``mcp``, ``httpx``);
* model backends — each backend's own :meth:`~hiagent.backends.model.base.Backend.preflight`
  (SDK present, credentials set, CLI logged in), reused as-is;
* agent — if named, that it is registered and its backends are checked;
* MCP reachability — only when an ``--mcp`` URL is given, a short connect attempt.

Each check is a :class:`Check`. :func:`run_checks` returns them; :func:`build_report` turns them
into the hi-stack **schema 1** report (shared by ``hirobot setup`` / ``hiwbc.setup``), and
:func:`report_ready` reduces to the single pass/fail the CLI maps to an exit code.

Schema 1 (the shared minimum): a report has ``tool`` / ``schema`` / ``mode`` / ``ready`` /
``targets``; each target has ``target`` / ``kind`` / ``ready`` / ``items``; each item has ``kind`` /
``name`` / ``required`` / ``status`` (one of eight values), plus optional ``how`` / ``error``.
``ready`` is true when every *required* item's status is in :data:`READY_STATUSES`; a non-required
item (the whole survey when no flag names a target) never makes the host "not ready".
"""
from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass

#: Backends with external requirements worth checking. ``echo`` is a test fixture (it needs a
#: Python ``responder`` that cannot come from the CLI), so it is not surveyed but is still valid.
KNOWN_BACKENDS = ("claude", "codex", "api")

#: Every backend name the CLI accepts (``echo`` included); anything else is an argument error.
VALID_BACKENDS = ("claude", "codex", "api", "echo")

#: The eight ``status`` values schema 1 permits.
STATUSES = ("ok", "missing", "installed", "downloaded", "failed", "blocked", "external", "unknown")

#: A *required* item with a status in this set keeps the host "ready" (schema-1 algorithm).
READY_STATUSES = frozenset({"ok", "installed", "downloaded", "external", "unknown"})

#: Optional-dependency probes: import name, the extra that provides it, and the backend it serves
#: (``None`` means it is not tied to one backend). The dependency is *required* only when that
#: backend is the one explicitly requested, so a bare survey never fails on a missing extra.
_OPTIONAL_DEPS = (
    ("anthropic", "claude", "claude"),
    ("mcp", "mcp", None),
    ("httpx", "openai", "api"),
)


@dataclass(frozen=True)
class Check:
    """One preflight check.

    ``ok`` / ``detail`` are the human verdict and one-line explanation. ``kind`` / ``required`` /
    ``status`` / ``how`` / ``error`` carry the schema-1 item fields; ``status`` defaults to
    ``"ok"`` / ``"missing"`` from ``ok`` when not given, so older positional ``Check(name, ok,
    detail)`` construction still behaves.
    """

    name: str
    ok: bool
    detail: str
    kind: str = "check"
    required: bool = False
    status: str = ""
    how: str = ""
    error: str = ""
    blocked_by: str = ""

    def __post_init__(self) -> None:
        if not self.status:
            object.__setattr__(self, "status", "ok" if self.ok else "missing")


def _module_installed(module: str) -> bool:
    """True if ``module`` can be imported, without importing it (no side effects)."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def check_optional_deps(requested_backend: str | None = None) -> list[Check]:
    """One check per optional dependency: importable or a ``pip install`` hint.

    A dependency is marked ``required`` only when the backend it serves is the one explicitly
    requested — otherwise it is informational and does not affect readiness.
    """
    checks = []
    for module, extra, served in _OPTIONAL_DEPS:
        present = _module_installed(module)
        required = served is not None and served == requested_backend
        how = "" if present else f"pip install 'hiagent[{extra}]'"
        detail = f"{module} is importable" if present else f"{module} is missing: {how}"
        checks.append(Check(name=f"dependency:{module}", ok=present, detail=detail,
                            kind="python", required=required,
                            status="ok" if present else "missing", how=how))
    return checks


def _backends_for(agent: str | None, backend: str | None) -> list[str]:
    """Which backends to check: an explicit one, else the agent's, else all known ones."""
    if backend is not None:
        return [backend]
    if agent is not None:
        from hiagent.agents import get_agent

        try:
            declared = get_agent(agent).backends
        except ValueError:
            return []  # unknown agent: the agent item reports it; the CLI turns it into exit 2
        if "*" in declared:
            return list(KNOWN_BACKENDS)
        # Keep only backends we know how to check, preserving the agent's order.
        return [b for b in declared if b in KNOWN_BACKENDS or b == "echo"]
    return list(KNOWN_BACKENDS)


def check_backend(name: str, required: bool = False) -> Check:
    """Run one backend's own ``preflight``. ``echo`` is a no-op test backend.

    A backend that cannot even be constructed is ``failed`` (we tried); one whose ``preflight``
    reports problems (SDK absent, credential unset) is ``missing``. Credential values never appear
    — only the backend's own one-line problem text, which says *set* / *not set*.
    """
    if name == "echo":
        return Check("backend:echo", True, "test backend, no external requirements",
                     kind="backend", required=required, status="ok")
    from hiagent.backends.model.base import create_backend

    try:
        backend = create_backend(name, {})
    except Exception as exc:  # noqa: BLE001 - any construction failure becomes a check failure
        err = f"{type(exc).__name__}: {exc}"
        return Check(f"backend:{name}", False, f"cannot check: {err}",
                     kind="backend", required=required, status="failed", error=err)
    problems = backend.preflight()
    if problems:
        msg = "; ".join(problems)
        return Check(f"backend:{name}", False, msg,
                     kind="backend", required=required, status="missing", error=msg)
    return Check(f"backend:{name}", True, "ready",
                 kind="backend", required=required, status="ok")


def check_agent(name: str) -> Check:
    """Check that agent ``name`` is registered (its backends are checked separately).

    Always ``required``: naming an agent is an explicit ask. An unknown name is reported here as
    ``missing`` and raised to an argument error (exit 2) by the CLI.
    """
    from hiagent.agents import get_agent

    try:
        spec = get_agent(name)
    except ValueError as exc:
        return Check(f"agent:{name}", False, str(exc),
                     kind="agent", required=True, status="missing", error=str(exc))
    kind = "wired" if spec.wired else "stub (registered but not wired end-to-end)"
    return Check(f"agent:{name}", True, f"registered, {kind}; backends={','.join(spec.backends)}",
                 kind="agent", required=True, status="ok")


def check_mcp(url: str, timeout_s: float = 5.0) -> Check:
    """Try to connect to an MCP server at ``url`` and list its tools. Needs ``hiagent[mcp]``.

    Always ``required`` (you asked for this URL). A missing ``mcp`` extra is ``blocked`` with
    ``blocked_by="mcp"`` pointing at the dependency item that stopped us before any connect
    attempt; a real connect failure is ``failed``.
    """
    if not _module_installed("mcp"):
        how = "pip install 'hiagent[mcp]'"
        return Check(f"mcp:{url}", False, f"needs the MCP client: {how}",
                     kind="mcp", required=True, status="blocked", how=how,
                     error="MCP client not installed", blocked_by="mcp")
    try:
        from hiagent.tools.mcp import connect_mcp
    except ImportError as exc:
        return Check(f"mcp:{url}", False, f"MCP client unavailable: {exc}",
                     kind="mcp", required=True, status="blocked", error=str(exc),
                     blocked_by="mcp")
    try:
        client, tools = connect_mcp(url, timeout_s=timeout_s)
    except Exception as exc:  # noqa: BLE001 - network/protocol/bad URL: report the kind, not a trace
        err = f"{type(exc).__name__}: {exc}"
        return Check(f"mcp:{url}", False, f"cannot connect: {err}",
                     kind="mcp", required=True, status="failed", error=err)
    try:
        return Check(f"mcp:{url}", True, f"connected, {len(tools)} tool(s)",
                     kind="mcp", required=True, status="ok")
    finally:
        _close_quietly(client)


def _close_quietly(client: object) -> None:
    close = getattr(client, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001, S110 - closing a client on the way out must not raise
            pass


def run_checks(*, agent: str | None = None, backend: str | None = None,
               mcp: Sequence[str] = ()) -> list[Check]:
    """All applicable checks, in a stable order. Pure survey — reads only, changes nothing.

    ``required`` is driven by intent: a dependency is required only for an explicitly requested
    backend, an explicitly requested ``backend`` is required, a named ``agent`` and each ``mcp``
    URL are required. With no flags every item is informational, so the survey is always ready.
    """
    checks = check_optional_deps(requested_backend=backend)
    if agent is not None:
        checks.append(check_agent(agent))
    for name in _backends_for(agent, backend):
        checks.append(check_backend(name, required=backend is not None and name == backend))
    for url in mcp:
        checks.append(check_mcp(url))
    return checks


def report_ready(checks: Sequence[Check]) -> bool:
    """Schema-1 readiness: every *required* item's status is in :data:`READY_STATUSES`."""
    return all(c.status in READY_STATUSES for c in checks if c.required)


def overall_ok(checks: Sequence[Check]) -> bool:
    """True only if every check passed (strict; used for the human summary line)."""
    return all(c.ok for c in checks)


def _bare_name(name: str) -> str:
    """Drop the ``kind:`` prefix the Check name carries, e.g. ``backend:claude`` -> ``claude``."""
    _, sep, rest = name.partition(":")
    return rest if sep else name


def _item(check: Check) -> dict:
    """One schema-1 item: the four required fields, plus any of ``how`` / ``error`` /
    ``blocked_by`` / ``detail``."""
    item: dict = {"kind": check.kind, "name": _bare_name(check.name),
                  "required": check.required, "status": check.status}
    if check.how:
        item["how"] = check.how
    if check.blocked_by:
        item["blocked_by"] = check.blocked_by
    if check.error:
        item["error"] = check.error
    if check.detail:
        item["detail"] = check.detail  # extra field (schema 1 allows own fields), kept for humans
    return item


def build_report(checks: Sequence[Check], *, agent: str | None = None,
                 mode: str = "check") -> dict:
    """Assemble the hi-stack schema-1 report around one target (``check`` mode only).

    hiAgent has nothing to apply, so every check lands in a single ``runtime`` target named after
    the requested agent (or ``"hiagent"``). ``mode`` is always ``"check"``.
    """
    ready = report_ready(checks)
    target = {
        "target": agent if agent is not None else "hiagent",
        "kind": "runtime",
        "ready": ready,
        "items": [_item(c) for c in checks],
    }
    return {
        "tool": "hiagent preflight",
        "schema": 1,
        "mode": mode,
        "ready": ready,
        "targets": [target],
    }
