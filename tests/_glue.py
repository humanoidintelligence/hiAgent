"""Load the hiBench glue (``examples/benchmark/hibench_policy.py``) by file path for the tests.

The glue is deliberately not an installed module (it lives in ``examples/benchmark/`` in the repo, not
in the ``hiagent`` package), so tests load it the same way hiBench's ``--policy path:Class`` does.
Needs hibench installed; callers ``pytest.importorskip("hibench")`` first.
"""
from __future__ import annotations

import importlib.util
import pathlib

_GLUE_PATH = (pathlib.Path(__file__).resolve().parent.parent
              / "examples" / "benchmark" / "hibench_policy.py")
_cached = None


def load_glue():
    """Import and return the glue module (cached). Raises if the file is missing."""
    global _cached
    if _cached is None:
        spec = importlib.util.spec_from_file_location("hibench_policy_glue", _GLUE_PATH)
        assert spec is not None and spec.loader is not None, _GLUE_PATH
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _cached = mod
    return _cached
