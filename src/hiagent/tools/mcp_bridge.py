"""An :class:`~hiagent.run.Bridge` that answers a cell's ``robot.*`` calls over MCP host tools.

The cell agents (``cap_x``, ``pyrua_lean``, ``hexashell``, ``fast_rua``) reach the robot through a
``robot`` proxy whose calls their ``run_episode`` forwards to ``bridge.call(name, args, kwargs)``.
Until now the only bridges were the task-world toys in tests. :class:`McpBridge` is the production
bridge: it holds the same MCP host tools the tool-call agents (``rpent``) drive — a hiRobot body
server's tools and, when present, a hiTool perception server's — and routes each ``robot.<name>(...)``
to the matching :class:`~hiagent.tools.base.HostTool`.

The cell writes ``robot.get_observation()``, ``robot.detect("cup")``, ``robot.send_actions(...)`` with
positional or keyword arguments; MCP tools take a JSON object, so :meth:`McpBridge.call` binds the
positional arguments against the tool's input schema (declaration order) and merges the keyword ones.
A tool result comes back as plain data the cell can use: a lone JSON text is decoded, otherwise the
text (and a count of any images) is returned. Camera images from the observation tool are captured
into a :class:`LatestObservation` so a later ``"camera:<name>"`` / ``"image:<index>"`` argument
resolves against the freshest frame, exactly as for the tool-call agents (see
:func:`hiagent.tools.mcp.resolve_image`).

Nothing in the four cell agents references this class; it is supplied to them through ``run``'s task
bridge, so the offline tests that pass a toy :class:`~hiagent.run.Bridge` are unaffected.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from hiagent.backends.model.base import Image, Text
from hiagent.run import Bridge
from hiagent.sandbox.host import CallFailed, Stop
from hiagent.tools.base import HostTool
from hiagent.types import Observation

#: Default name of the MCP tool whose result carries the current camera images.
OBSERVATION_TOOL = "get_observation"


class LatestObservation(Observation):
    """An :class:`~hiagent.types.Observation` whose images track the last observation call.

    :func:`~hiagent.tools.mcp.resolve_image` reads ``images`` live, so a perception tool called after
    an observation resolves ``camera:``/``image:`` against the freshest frame. Images are keyed by the
    episode's camera names when known, else positionally, so ``image:<index>`` always works and
    ``camera:<name>`` works when the names are known. This mirrors the holder the tool-call agents
    keep (``hiagent.agents.rpent``); it lives here too so ``tools`` has its own copy.
    """

    def __init__(self, instruction: str, cameras: Sequence[str] = ()) -> None:
        super().__init__(instruction=instruction, images={})
        self._cameras = tuple(cameras)

    def update(self, images: Sequence[bytes]) -> None:
        fresh: dict[str, bytes] = {}
        for i, data in enumerate(images):
            key = self._cameras[i] if i < len(self._cameras) else f"image_{i}"
            fresh[key] = data
        self.images = fresh


class McpBridge(Bridge):
    """Answer a cell's ``robot.*`` calls with MCP host tools.

    Args:
        tools: The wrapped host tools, as :func:`hiagent.tools.mcp.connect_mcp` returns them (a
            hiRobot body server's tools and, optionally, a hiTool perception server's), merged into
            one name-to-tool map. A duplicate name is an error.
        instruction: The task text, returned by :meth:`observe`.
        cameras: Camera names, for keying captured observation images.
        observation_tool: The tool whose result carries camera images to capture.
    """

    def __init__(self, tools: Sequence[HostTool], *, instruction: str,
                 cameras: Sequence[str] = (), observation_tool: str = OBSERVATION_TOOL) -> None:
        self._tools: dict[str, HostTool] = {}
        for tool in tools:
            name = tool.definition.name
            if name in self._tools:
                raise ValueError(f"two MCP tools named {name!r}; tool names must be unique")
            self._tools[name] = tool
        self._holder = LatestObservation(instruction, cameras)
        self._observation_tool = observation_tool
        self._episode_over = False

    def observe(self) -> Observation:
        return self._holder

    def done(self) -> bool:
        return self._episode_over

    def end_episode(self, reason: str = "the episode is over") -> None:
        """Mark the episode over; the next cell robot call stops the cell (:class:`Stop`)."""
        self._episode_over = True
        self._reason = reason

    def call(self, name: str, args: Sequence[Any] = (), kwargs: Mapping[str, Any] | None = None) -> Any:
        if self._episode_over:
            raise Stop(getattr(self, "_reason", "the episode is over"))
        tool = self._tools.get(name)
        if tool is None:
            raise CallFailed("UnknownTool",
                             f"no such tool {name!r}; available: {sorted(self._tools)}")
        arguments = self._bind(tool, tuple(args), dict(kwargs or {}))
        parts, failed = tool.call(arguments, self._holder)
        if name == self._observation_tool and not failed:
            images = [p.data for p in parts if isinstance(p, Image)]
            if images:
                self._holder.update(images)
        value = self._value(parts)
        if failed:
            raise CallFailed("ToolError", value if isinstance(value, str) else json.dumps(value))
        return value

    def _bind(self, tool: HostTool, args: tuple, kwargs: dict) -> dict[str, Any]:
        """Bind positional ``args`` against the tool's schema order and merge ``kwargs``."""
        schema = tool.definition.input_schema or {}
        props = list((schema.get("properties") or {}).keys())
        name = tool.definition.name
        arguments = dict(kwargs)
        if len(args) > len(props):
            raise CallFailed("BadArguments",
                             f"{name}: {len(args)} positional arguments for {len(props)} "
                             f"parameters {props}; pass the extras by keyword")
        for i, value in enumerate(args):
            key = props[i]
            if key in arguments:
                raise CallFailed("BadArguments",
                                 f"{name}: {key!r} given both positionally and by keyword")
            arguments[key] = value
        return arguments

    def _value(self, parts: Sequence[Any]) -> Any:
        """Translate result parts into a plain Python value the cell can use."""
        texts = [p.text for p in parts if isinstance(p, Text)]
        images = sum(1 for p in parts if isinstance(p, Image))
        if len(texts) == 1 and images == 0:
            try:
                return json.loads(texts[0])
            except (ValueError, TypeError):
                return texts[0]
        text = "\n".join(texts)
        if images:
            return {"text": text, "images": images}
        return text


__all__ = ("OBSERVATION_TOOL", "LatestObservation", "McpBridge")
