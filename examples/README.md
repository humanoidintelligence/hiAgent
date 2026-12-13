# Examples

How to use hiAgent, as scripts you copy and run. Each is loaded by path, not
installed with the package; they build on the core and, for scoring, on the
hiBench glue in [`examples/benchmark/`](benchmark/) (the dependency runs one way:
`examples/custom_agent_eval/` → `examples/benchmark/` → core). Model credentials
come from the environment (see [`.env.example`](../.env.example)).

| Directory | Shows |
|---|---|
| [`examples/benchmark/`](benchmark/) | The hiBench glue (`hibench_policy.py:HiAgentPolicy`, loaded by path) plus the LIBERO eval scripts: `hibench_libero.sh` (single process) and `launch.py` (split a suite across GPU-bound workers and `hibench merge` the results; runs offline on the toy `reach` benchmark). |
| [`custom_agent_eval/`](custom_agent_eval/) | Register an agent kept outside hiAgent's source, smoke-test it offline, then score it on a hiBench suite. |

Each directory has its own README with the exact commands.
