"""The ``api`` backend must build without ``anthropic`` or the ``mcp`` client.

``backend=api`` is the Qwen path for bench runs. Importing the backend module and constructing
it through ``create_backend`` must not pull the Anthropic SDK or the mcp client — only httpx. We
prove it in a subprocess whose import system refuses both, rather than relying on what happens
to be installed here.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap

PROBE = textwrap.dedent('''
    import sys, importlib.abc

    BLOCKED = ("anthropic", "mcp")

    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ImportError(f"blocked {name} (simulating an env without it)")
            return None

    sys.meta_path.insert(0, Blocker())

    import hiagent
    from hiagent.backends.model.base import create_backend
    backend = create_backend("api", {
        "model": "qwen3-vl-plus",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DASHSCOPE_API_KEY",
        "extra_body": {"enable_thinking": False},
    })
    assert backend.name == "api"
    # preflight imports httpx (installed) but never a blocked module.
    backend.preflight()

    for mod in BLOCKED:
        assert mod not in sys.modules, f"{mod} was imported building the api backend"

    print("OK")
''')


def test_api_backend_builds_without_anthropic_or_mcp():
    proc = subprocess.run([sys.executable, "-c", PROBE], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert proc.stdout.strip().endswith("OK"), proc.stdout
