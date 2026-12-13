#!/usr/bin/env bash
# eval.sh — score a custom agent on a hiBench suite, remote mode (policy/env split).
#
# A thin wrapper over examples/benchmark/hibench_libero.sh: it defaults AGENT to this example's custom
# agent (passed by pkg.module:object path, so nothing is added to hiAgent), then hands off. All the
# real work — start `hiagent serve`, wait for it, `hibench run ... --policy
# examples/benchmark/hibench_policy.py:HiAgentPolicy -p agent=... -p endpoint=...`, clean up — lives in
# that script; this wrapper only fixes the identity default so the example is one command.
#
# Everything hibench_libero.sh reads still applies and can be overridden by exporting it:
#   AGENT BACKEND SUITE TASKS TRIALS MAX_STEPS OUT_DIR HOST PORT
#
# Prerequisites (the bench environment), same as examples/benchmark/hibench_libero.sh:
#   pip install -e ".[bench]"          # hirobot[mcp] (not on PyPI; see its docs); the core has no hibench dependency
#   pip install "hibench[libero]"      # hibench + the suite (not on PyPI; see its docs)
#   export MUJOCO_GL=egl
#   export LIBERO_CONFIG_PATH=/path/to/libero/config
#   # model credentials from the environment (ANTHROPIC_API_KEY for claude, api_key_env for api)
#
# Example:
#   SUITE=libero_spatial TASKS=0 TRIALS=1 OUT_DIR=runs/my_agent \
#       ./examples/custom_agent_eval/eval.sh
set -euo pipefail

# Default identity: this example's custom agent, reached by path (no fork, no entry point needed).
# Override with AGENT=<built-in name | entry-point name | pkg.module:object> to score another agent.
export AGENT="${AGENT:-examples.custom_agent_eval.my_agent:SPEC}"
export BACKEND="${BACKEND:-claude}"

# Resolve the canonical script from this wrapper's own location, so any cwd works.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../.." && pwd)"
CANONICAL="${REPO_ROOT}/examples/benchmark/hibench_libero.sh"

if [ ! -x "${CANONICAL}" ]; then
    echo "cannot find examples/benchmark/hibench_libero.sh at ${CANONICAL}" >&2
    exit 1
fi

echo "+ AGENT=${AGENT} BACKEND=${BACKEND} ${CANONICAL}"
exec "${CANONICAL}" "$@"
