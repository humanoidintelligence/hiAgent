"""Plain data types shared by agents, backends and callers.

hiAgent does not know robots: a caller (an evaluation harness, a robot runtime) fills an
:class:`Observation` and an :class:`ActionSpec`, and executes the :class:`Decision` it gets back.
Nothing here imports a robot, simulator or model SDK.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ActionSpec:
    """What one native action vector means.

    Attributes:
        size: Length of every action vector.
        low: Per-dimension lower bounds, or ``None`` for unbounded.
        high: Per-dimension upper bounds, or ``None`` for unbounded.
        names: Optional per-dimension names (e.g. ``["dx", "dy", "dz", "gripper"]``).
        description: Free text the model reads: units, frame, rotation and gripper conventions.
    """

    size: int
    low: tuple[float, ...] | None = None
    high: tuple[float, ...] | None = None
    names: tuple[str, ...] | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if type(self.size) is not int or not 1 <= self.size <= 256:
            raise ValueError("ActionSpec.size must be an int in [1, 256]")
        for label, bound in (("low", self.low), ("high", self.high), ("names", self.names)):
            if bound is not None and len(bound) != self.size:
                raise ValueError(f"ActionSpec.{label} must have {self.size} entries")
        if (self.low is not None and self.high is not None
                and any(lo > hi for lo, hi in zip(self.low, self.high))):
                raise ValueError("ActionSpec.low must not exceed high")

    def to_dict(self) -> dict[str, Any]:
        return {"size": self.size, "low": None if self.low is None else list(self.low),
                "high": None if self.high is None else list(self.high),
                "names": None if self.names is None else list(self.names),
                "description": self.description}

    def check(self, vector: Any) -> str | None:
        """Return why ``vector`` is not a valid action, or ``None`` if it is."""
        if not isinstance(vector, list) or len(vector) != self.size:
            return f"each action must be a list of {self.size} numbers"
        for i, value in enumerate(vector):
            if type(value) not in (int, float) or not math.isfinite(value):
                return f"action[{i}] must be a finite number"
            if self.low is not None and value < self.low[i]:
                return f"action[{i}]={value} is below the lower bound {self.low[i]}"
            if self.high is not None and value > self.high[i]:
                return f"action[{i}]={value} is above the upper bound {self.high[i]}"
        return None


@dataclass(frozen=True)
class EpisodeContext:
    """Fixed facts about one episode, given to :meth:`EpisodeAgent.start_episode`.

    Attributes:
        action_spec: The native action contract.
        state_names: Names of the entries of :attr:`Observation.state`.
        cameras: Camera names, in the order images are attached.
        control_limit: Most controls (action vectors) the caller will execute in the episode.
        max_policy_calls: Most :meth:`EpisodeAgent.act` calls the caller allows, or ``None``.
        replan_interval: If set, caps the chunk length (the caller replans this often).
    """

    action_spec: ActionSpec
    state_names: tuple[str, ...] = ()
    cameras: tuple[str, ...] = ()
    control_limit: int = 1000
    max_policy_calls: int | None = None
    replan_interval: int | None = None


@dataclass
class Observation:
    """One public observation.

    Attributes:
        instruction: The task text.
        images: Camera name to encoded image bytes (PNG or JPEG).
        state: Declared robot state, ordered as :attr:`EpisodeContext.state_names`, or ``None``.
        step: The caller's control counter when this was observed.
    """

    instruction: str
    images: Mapping[str, bytes] = field(default_factory=dict)
    state: Sequence[float] | None = None
    step: int = 0


@dataclass
class Usage:
    """Token and request counters. ``None`` means the backend did not report the value."""

    requests: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    complete: bool = True

    def add(self, other: Usage) -> None:
        self.requests += other.requests
        for name in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                     "cache_creation_input_tokens"):
            mine, theirs = getattr(self, name), getattr(other, name)
            if theirs is not None:
                setattr(self, name, (mine or 0) + theirs)
        self.complete = self.complete and other.complete

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class Decision:
    """What :meth:`EpisodeAgent.act` returns.

    Exactly one of these holds: ``actions`` is non-empty (execute them in order), or
    ``stop_reason`` is set (``"task_complete"`` or ``"safety_stop"``; execute nothing).

    Attributes:
        actions: Native action vectors, at most the chunk limit.
        stop_reason: Set when the model stops the episode.
        reason: The model's short public explanation.
        usage: Tokens and requests spent in this call.
        tool_calls: Host-tool calls (e.g. hiTool) the model made before deciding.
    """

    actions: list[list[float]]
    stop_reason: str | None
    reason: str
    usage: Usage
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def stop(self) -> bool:
        return self.stop_reason is not None


@dataclass(frozen=True)
class Feedback:
    """What the caller reports after executing a :class:`Decision`.

    Attributes:
        executed_steps: How many of the decision's actions actually ran (a prefix).
        note: Optional public note for the model (e.g. "stopped by safety layer").
    """

    executed_steps: int
    note: str | None = None


class AgentError(RuntimeError):
    """The agent could not produce a decision.

    Attributes:
        category: ``"infrastructure"`` (transport, credentials, retries exhausted) or
            ``"policy"`` (the model refused or kept failing the contract). Callers report the
            two separately; an infrastructure error is not a policy failure.
        code: A short machine-readable code.
    """

    def __init__(self, code: str, message: str = "", *, category: str = "infrastructure") -> None:
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.category = category
