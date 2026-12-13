"""The ``hiagent`` core package must not import ``hibench``.

After the method/hibench decoupling, the hiBench policy is glue outside the package
(``examples/benchmark/hibench_policy.py``), loaded by hiBench's ``--policy path:Class``. The core
(``hiagent`` and its submodules, including ``hiagent.bench`` which keeps the hibench-free
``run_on_robot``) must import cleanly with no ``hibench`` on the import path.

Run in a subprocess so the assertion is not polluted by a ``hibench`` another test already imported
into this process's ``sys.modules``.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap

PROBE = textwrap.dedent('''
    import sys
    import hiagent
    import hiagent.bench
    import hiagent.serve
    import hiagent.run
    import hiagent.agents
    assert "hibench" not in sys.modules, sorted(m for m in sys.modules if "hibench" in m)
    print("OK")
''')


def test_core_imports_do_not_pull_hibench():
    proc = subprocess.run([sys.executable, "-c", PROBE], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert proc.stdout.strip().endswith("OK"), proc.stdout
