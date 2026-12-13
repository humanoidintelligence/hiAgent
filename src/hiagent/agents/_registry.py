"""The agent registry machinery: :class:`AgentSpec`, the registry and its accessors.

An :class:`AgentSpec` records an agent's name, the backends it can run on, and a lazy builder.
:func:`build_agent` constructs the agent object (an episode agent such as
:class:`hiagent.agents.tool_calls.ToolCallsAgent`).

There is no built-in notion of agent *kind* here. Agents dispatch by capability (whether they
expose ``run_episode``; see :mod:`hiagent.run`), so the registry does not classify them. The
README sketches a loose A/B/C grouping for the reader, but that is prose only: nothing in the code
keys off it, and a new agent needs no category.

The actual agent registrations live in this package's ``__init__`` so that ``import
hiagent.agents`` wires them up; this module only holds the machinery.
"""
from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

#: A builder makes an agent instance. It receives the backend handle the caller chose,
#: the agent settings, host tools, and the id to record with results.
Builder = Callable[..., Any]

#: The ways a caller's tools can reach an agent (see :attr:`AgentSpec.tools_via`).
TOOLS_VIA = ("tools", "bridge")

#: The setuptools entry-point group an installed package declares its agents under, the same shape
#: hiBench uses for ``hibench.policies``. Each entry point loads to an :class:`AgentSpec` or a
#: zero-argument callable returning one. These are discovered lazily and cached (see
#: :func:`_entry_point_specs`), so importing this package stays cheap and pulls no optional deps.
ENTRY_POINT_GROUP = "hiagent.agents"


@dataclass(frozen=True)
class AgentSpec:
    """One registered agent.

    Attributes:
        name: Registry name, e.g. ``"tool_calls"``.
        backends: Backend names this agent can run on (see :mod:`hiagent.run`). ``"*"`` means any.
        build: Lazy builder; called by :func:`build_agent`.
        description: One line for listings and the diagram.
        wired: Whether the agent is actually wired end-to-end (vs. registered but stubbed).
        tools: Tool names the caller must provide (hiRobot / hiVLA MCP names such as
            ``"get_observation"``), not counting the tools the agent brings itself (``finish``,
            ``python``, the shell tools). Checked by :func:`check_tools`.
        tools_via: How the caller's tools reach the agent. ``"tools"``: as host tools the model
            calls directly. ``"bridge"``: through an :class:`~hiagent.tools.mcp_bridge.McpBridge`
            that backs the ``robot`` proxy inside the agent's cell or workspace.
    """

    name: str
    build: Builder
    backends: tuple[str, ...] = ("*",)
    description: str = ""
    wired: bool = False
    tools: tuple[str, ...] = ()
    tools_via: str = "tools"

    def __post_init__(self) -> None:
        if self.tools_via not in TOOLS_VIA:
            raise ValueError(f"agent {self.name!r}: tools_via must be one of {TOOLS_VIA}, "
                             f"got {self.tools_via!r}")


_REGISTRY: dict[str, AgentSpec] = {}

#: Entry-point agents, loaded once on first need and cached here (``None`` = not loaded yet).
_ENTRY_POINTS: dict[str, AgentSpec] | None = None


def register(spec: AgentSpec) -> AgentSpec:
    """Add an agent spec. Raises only if the name is taken."""
    if spec.name in _REGISTRY:
        raise ValueError(f"agent {spec.name!r} is already registered")
    _REGISTRY[spec.name] = spec
    return spec


def _coerce_spec(obj: Any, origin: str) -> AgentSpec:
    """Turn an entry-point / path target into an :class:`AgentSpec`.

    ``obj`` may already be an :class:`AgentSpec`, or a zero-argument callable that returns one.
    ``origin`` names where it came from, for a clear error.
    """
    if callable(obj) and not isinstance(obj, AgentSpec):
        obj = obj()
    if not isinstance(obj, AgentSpec):
        # ValueError (not TypeError) to keep get_agent's one failure type across all resolution paths.
        raise ValueError(  # noqa: TRY004
            f"{origin} did not provide an AgentSpec (got {type(obj).__name__})")
    return obj


def _entry_point_specs() -> dict[str, AgentSpec]:
    """Discover and cache agents declared under the ``hiagent.agents`` entry-point group.

    Loaded once, lazily, so a bare ``import hiagent.agents`` neither scans metadata nor imports a
    user package. A built-in name is never overridden; two entry points under the same name is an
    error that names both. A single entry point that fails to load raises with its name, rather than
    being silently dropped.
    """
    global _ENTRY_POINTS
    if _ENTRY_POINTS is not None:
        return _ENTRY_POINTS
    from importlib import metadata

    found: dict[str, AgentSpec] = {}
    sources: dict[str, str] = {}
    eps = metadata.entry_points()
    # Python 3.10+: entry_points(group=...); older mapping API as a fallback.
    selected = eps.select(group=ENTRY_POINT_GROUP) if hasattr(eps, "select") \
        else eps.get(ENTRY_POINT_GROUP, [])
    for ep in selected:
        if ep.name in _REGISTRY:
            raise ValueError(f"entry point {ep.name!r} (from {ep.value!r}) clashes with a built-in "
                             "agent; choose another name")
        if ep.name in found:
            raise ValueError(f"two {ENTRY_POINT_GROUP} entry points named {ep.name!r}: "
                             f"{sources[ep.name]!r} and {ep.value!r}")
        try:
            target = ep.load()
        except Exception as exc:  # surface which entry point broke, not a bare trace
            raise ValueError(f"entry point {ep.name!r} ({ep.value!r}) failed to load: {exc}") from exc
        found[ep.name] = _coerce_spec(target, f"entry point {ep.name!r} ({ep.value!r})")
        sources[ep.name] = ep.value
    _ENTRY_POINTS = found
    return found


def _load_path(path: str) -> AgentSpec:
    """Load an agent from a ``pkg.module:obj`` path, as a user names it to ``--agent`` / ``-p agent=``.

    Imports ``pkg.module`` and reads ``obj`` from it; ``obj`` is an :class:`AgentSpec` or a
    zero-argument callable returning one. Errors say exactly what went wrong (module missing,
    attribute missing, wrong type), not a bare "unknown agent".
    """
    module_name, sep, attr = path.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"agent path {path!r} must be 'pkg.module:object'")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError(f"cannot import module {module_name!r} for agent path {path!r}: {exc}") from exc
    try:
        target = getattr(module, attr)
    except AttributeError as exc:
        raise ValueError(f"module {module_name!r} has no attribute {attr!r} for agent path "
                         f"{path!r}") from exc
    return _coerce_spec(target, f"agent path {path!r}")


def get_agent(name: str) -> AgentSpec:
    """The :class:`AgentSpec` for ``name``: a built-in, an entry-point agent, or a path.

    Resolution order: built-in registry first, then ``hiagent.agents`` entry points, then — if
    ``name`` looks like a ``pkg.module:object`` path (has a ``:``) — an import of that path. An
    installed package's agent and a local ``pkg.module:object`` both work with no change to hiAgent.
    Raises :class:`ValueError` if none match.
    """
    if name in _REGISTRY:
        return _REGISTRY[name]
    external = _entry_point_specs()
    if name in external:
        return external[name]
    if ":" in name:
        return _load_path(name)
    known = sorted(_REGISTRY)
    extra = f"; entry-point agents: {sorted(external)}" if external else ""
    raise ValueError(f"unknown agent {name!r}; known: {known}{extra}. Pass a 'pkg.module:object' "
                     "path or install a package declaring a 'hiagent.agents' entry point.")


def list_agents(include_external: bool = False) -> list[AgentSpec]:
    """Registered agents, sorted by name.

    Built-in agents only by default. ``include_external=True`` also discovers and loads the
    ``hiagent.agents`` entry points (which may import user packages and their dependencies), so it is
    opt-in rather than the default for a plain listing.
    """
    specs = dict(_REGISTRY)
    if include_external:
        specs.update(_entry_point_specs())
    return sorted(specs.values(), key=lambda s: s.name)


def build_agent(name: str, *args: Any, **kwargs: Any) -> Any:
    """Build the agent registered under ``name``."""
    return get_agent(name).build(*args, **kwargs)


def missing_tools(name: str, available: Iterable[str]) -> list[str]:
    """The tool names agent ``name`` needs that are not in ``available``, in declared order."""
    have = set(available)
    return [t for t in get_agent(name).tools if t not in have]


def check_tools(name: str, available: Iterable[str]) -> None:
    """Raise :class:`ValueError` if agent ``name`` needs a tool that is not in ``available``.

    Call this before the model runs, with the names of the tools the caller actually provides, so a
    missing tool fails up front instead of as an unknown-tool error mid-episode.
    """
    have = sorted(set(available))
    missing = missing_tools(name, have)
    if missing:
        raise ValueError(f"agent {name!r} needs tools {missing} that the caller does not provide; "
                         f"available: {have}")


__all__ = (
    "ENTRY_POINT_GROUP",
    "TOOLS_VIA",
    "AgentSpec",
    "Builder",
    "build_agent",
    "check_tools",
    "get_agent",
    "list_agents",
    "missing_tools",
    "register",
)
