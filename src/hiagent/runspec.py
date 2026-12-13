"""The run spec: a deterministic fingerprint of what produced a :class:`~hiagent.run.RunResult`.

hiBench's ``run_spec`` uses it to decide whether two runs may be merged or resumed, and a training
pipeline can store it in checkpoint metadata (a changed prompt or tool description means the training
distribution moved and the model must be retrained). So the hash must cover everything that changes
the model's input distribution: the agent name, its prompt, and the tool interface the model sees.

"Tool return text" in the task note means the tool's *declared* output contract, i.e. what the
schema says the tool does and returns, not a concrete runtime return value. A specific return value
varies per episode, so hashing it would make the fingerprint non-deterministic and useless for
merge/resume decisions. We therefore hash each tool's ``name``, ``description`` and
``input_schema`` (the description is where a tool's "what you get back" text lives); the hash is
stable across runs with the same configuration.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

#: How many hex characters of the sha256 digest to keep. 16 hex chars = 64 bits, plenty to tell
#: configurations apart while staying short in logs and metadata.
HASH_LEN = 16


def _tool_fingerprint(tool: Any) -> dict[str, Any]:
    """A tool's identity for the hash: name, description, and argument schema, in a stable shape.

    Accepts a backend ``ToolDef``, a host tool exposing ``.definition`` (a ``ToolDef``), or a
    mapping with those keys. Unknown shapes contribute their ``repr`` so an odd tool still changes
    the hash rather than being silently dropped.
    """
    definition = getattr(tool, "definition", tool)
    name = getattr(definition, "name", None)
    description = getattr(definition, "description", None)
    input_schema = getattr(definition, "input_schema", None)
    if name is None and isinstance(definition, Mapping):
        name = definition.get("name")
        description = definition.get("description")
        input_schema = definition.get("input_schema")
    if name is None:
        return {"repr": repr(tool)}
    return {"name": name, "description": description,
            "input_schema": dict(input_schema) if isinstance(input_schema, Mapping) else input_schema}


def _canonical(value: Any) -> str:
    """Stable JSON: keys sorted, no insignificant whitespace, non-JSON values via ``repr``."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=repr)


def config_hash(*, agent: str, prompt: str | None, tools: Sequence[Any] = (),
                model: str | None = None, version: str | None = None) -> str:
    """A deterministic short hash over the agent name, prompt, tool interface, model id, version.

    Same inputs always give the same hash; changing the prompt or any tool's name/description/schema
    changes it; tool order does not (tools are sorted by name first). Returns a lowercase hex string
    of :data:`HASH_LEN` characters.
    """
    fingerprints = sorted((_tool_fingerprint(t) for t in tools),
                          key=lambda f: str(f.get("name", f.get("repr", ""))))
    payload = {"agent": agent, "prompt": prompt, "tools": fingerprints,
               "model": model, "version": version}
    digest = hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()
    return digest[:HASH_LEN]


def run_spec(*, agent: str, prompt: str | None, tools: Sequence[Any] = (),
             model: str | None = None, version: str | None = None) -> dict[str, Any]:
    """The run-spec dict hiBench and hiTrain read: the identifying fields plus their ``config_hash``.

    Keys: ``agent``, ``model``, ``hiagent_version``, ``config_hash``. The hash is computed from the
    same inputs by :func:`config_hash`.
    """
    return {
        "agent": agent,
        "model": model,
        "hiagent_version": version,
        "config_hash": config_hash(agent=agent, prompt=prompt, tools=tools,
                                   model=model, version=version),
    }


__all__ = ("HASH_LEN", "config_hash", "run_spec")
