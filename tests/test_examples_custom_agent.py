"""The custom-agent example registers and runs without touching hiAgent or hibench.

Guards the examples/custom_agent_eval recipe: the example module imports with no hibench present,
exposes a well-formed AgentSpec, and runs end to end on the echo backend via its pkg.module:object
path — the exact path the README and eval.sh hand to `hiagent run` / `-p agent=`.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = REPO_ROOT / "examples" / "custom_agent_eval" / "my_agent.py"
AGENT_PATH = "examples.custom_agent_eval.my_agent:SPEC"


def _load_module():
    """Import the example module by file path (mirrors how a user package would ship it)."""
    spec = importlib.util.spec_from_file_location("ex_custom_agent_eval_my_agent", EXAMPLE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_file_exists():
    assert EXAMPLE.is_file(), f"missing {EXAMPLE}"


def test_imports_without_hibench():
    """In a fresh interpreter, importing the example must not pull in hibench.

    Checked in a subprocess so another test in this suite that loads hibench cannot pollute the
    result via the shared ``sys.modules``.
    """
    code = textwrap.dedent(f"""
        import importlib.util, sys
        spec = importlib.util.spec_from_file_location("m", r"{EXAMPLE}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert "hibench" not in sys.modules, sorted(k for k in sys.modules if "bench" in k)
        assert mod.SPEC.name == "my_agent"
    """)
    env_path = os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT),
                                os.environ.get("PYTHONPATH", "")])
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            check=False, env={**os.environ, "PYTHONPATH": env_path})
    assert result.returncode == 0, result.stderr


def test_spec_shape():
    from hiagent.agents import AgentSpec

    module = _load_module()
    assert isinstance(module.SPEC, AgentSpec)
    assert module.SPEC.name == "my_agent"
    assert module.SPEC.wired is True
    assert "echo" in module.SPEC.backends


def test_runs_end_to_end_on_echo():
    """The documented path form resolves, builds and finishes on echo."""
    from hiagent.cli import main

    rc = main(["run", "--agent", AGENT_PATH, "--task", "pick up the cup",
               "--backend", "echo"])
    assert rc == 0


def test_json_output_carries_run_spec(capsys):
    from hiagent.cli import main

    rc = main(["run", "--agent", AGENT_PATH, "--task", "t", "--backend", "echo", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["stop_reason"]
    assert payload["config_hash"]
    assert payload["run_spec"]["agent"] == "my_agent"


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-v"]))
