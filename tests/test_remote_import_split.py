"""The remote bench path must not pull ``anthropic`` or the ``mcp`` client.

A bench environment installs ``hiagent`` with no extras plus ``hirobot[mcp]`` and the hiBench glue
(``examples/benchmark/hibench_policy.py``): no ``anthropic`` (the model SDK lives in the serve process), and
the ``mcp`` *client* is reached only through hirobot. So loading the glue and building
``HiAgentPolicy`` in remote mode must work with those modules absent. We prove it in a subprocess
whose import system refuses ``anthropic`` and the ``mcp`` client, rather than relying on whatever
happens to be installed here. The glue needs hibench (its ``Policy`` base), so this test is skipped
without it.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("hibench")

_GLUE = pathlib.Path(__file__).resolve().parent.parent / "examples" / "benchmark" / "hibench_policy.py"

PROBE = textwrap.dedent('''
    import importlib.util
    import sys, importlib.abc, importlib.machinery

    BLOCKED = ("anthropic", "mcp")

    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            top = name.split(".")[0]
            if top in BLOCKED:
                raise ImportError(f"blocked {name} (simulating a bench env without it)")
            return None

    sys.meta_path.insert(0, Blocker())

    # The remote path: load the glue by file path (as hiBench's --policy does) and build it with an
    # endpoint. Neither loading the module nor constructing the policy may touch a blocked module.
    import hiagent
    import hiagent.serve
    import hiagent.bench
    spec = importlib.util.spec_from_file_location("hibench_policy_glue", sys.argv[1])
    glue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(glue)
    HiAgentPolicy = glue.HiAgentPolicy

    policy = HiAgentPolicy(agent="rpent", backend="claude",
                           endpoint="http://127.0.0.1:8021")
    # identity vs location: endpoint is a location option, the rest are identity.
    assert "endpoint" not in policy.identity_options, policy.identity_options
    assert policy.identity_options["agent"] == "rpent"
    assert policy.identity_options["backend"] == "claude"
    assert policy.location == {"endpoint": "http://127.0.0.1:8021"}
    # The config the POST body carries is the identity config (no endpoint, no version tag).
    cfg = policy._config()
    assert cfg["agent"] == "rpent" and "endpoint" not in cfg and "hiagent_version" not in cfg
    # The run identity takes the class's name attribute, not the random module name it was loaded as.
    assert HiAgentPolicy.name == "hiagent"

    for mod in BLOCKED:
        assert mod not in sys.modules, f"{mod} was imported on the remote path"

    print("OK")
''')


def test_remote_path_imports_without_anthropic_or_mcp():
    proc = subprocess.run([sys.executable, "-c", PROBE, str(_GLUE)],
                          check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert proc.stdout.strip().endswith("OK"), proc.stdout


def test_import_hiagent_bench_pulls_neither_at_module_load():
    """Even with them installed, importing the core bench module must not eagerly load them."""
    probe = textwrap.dedent('''
        import sys
        import hiagent.bench  # noqa: F401
        import hiagent.serve  # noqa: F401
        assert "anthropic" not in sys.modules
        assert "mcp" not in sys.modules
        assert "hibench" not in sys.modules
        print("OK")
    ''')
    proc = subprocess.run([sys.executable, "-c", probe], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert proc.stdout.strip().endswith("OK")
