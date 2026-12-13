#!/usr/bin/env bash
# hibench_libero.sh — single-process LIBERO eval, remote mode (hiAgent policy/env split).
#
# What it does: starts `hiagent serve` (the agent runs here, in the hiAgent environment),
# then `hibench run` scores one LIBERO suite against it, loading the policy glue
# (examples/benchmark/hibench_policy.py:HiAgentPolicy) by file path and pointing it at this serve over
# `-p endpoint=`. The serve process is started in the background and killed on exit (incl. errors).
#
# This is a minimal, single-process example meant to be copied and edited. To fan a suite across
# several GPUs in parallel, use examples/benchmark/launch.py instead (sharding + hibench merge);
# this script deliberately does not do that.
#
# Prerequisites (the bench environment):
#   pip install -e ".[bench]"       # in the hiAgent env: hirobot[mcp] (not on PyPI; see its docs); core has no hibench
#   pip install "hibench[libero]"   # hibench itself + the LIBERO suite (not on PyPI; see its docs)
#   export MUJOCO_GL=egl            # or osmesa
#   export LIBERO_CONFIG_PATH=/path/to/libero/config
#   # Model credentials come from the environment, never written here:
#   #   claude backend: ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN + ANTHROPIC_BASE_URL for a gateway)
#   #   api backend:    the var named by the agent's api_key_env (default OPENAI_API_KEY),
#   #                   and base_url_env if the agent sets one (e.g. a per-workspace URL)
#
# The run identity (`-p agent=`, `-p backend=`) is fixed in this script so every run of it is the
# same spec; paths, ports and credentials come from the environment. Override identity or knobs by
# exporting the vars below. Example:
#   TASKS=0 TRIALS=1 OUT_DIR=runs/smoke ./examples/benchmark/hibench_libero.sh
#   AGENT=rpent BACKEND=claude SUITE=libero_spatial ./examples/benchmark/hibench_libero.sh
set -euo pipefail

# --- Identity (fixed per script; export to override) ---
AGENT="${AGENT:-rpent}"           # hiAgent agent, passed as -p agent=
BACKEND="${BACKEND:-claude}"      # model backend, passed as -p backend=

# --- Suite / knobs (paths and sizing via env) ---
SUITE="${SUITE:-libero}"          # hiBench benchmark name (libero, libero_spatial, ...)
TASKS="${TASKS:-0}"               # task ids, e.g. 0 or 0-9 or 0,2,4
TRIALS="${TRIALS:-1}"             # episodes per task (empty = benchmark protocol default)
MAX_STEPS="${MAX_STEPS:-}"        # step budget (empty = per-task default)
OUT_DIR="${OUT_DIR:-runs/libero_${AGENT}}"

# --- Serve location (not part of identity) ---
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8021}"
ENDPOINT="http://${HOST}:${PORT}"

# Glue path is resolved from this script's own location, so any cwd works.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POLICY="${SCRIPT_DIR}/hibench_policy.py:HiAgentPolicy"

mkdir -p "${OUT_DIR}"

# Start the resident agent server in the background; kill it on any exit.
hiagent serve --host "${HOST}" --port "${PORT}" >"${OUT_DIR}/serve.log" 2>&1 &
SERVE_PID=$!
cleanup() { kill "${SERVE_PID}" 2>/dev/null || true; wait "${SERVE_PID}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

# Wait for the port to accept connections (serve answers /episodes on POST/DELETE; any HTTP
# response, including 501 to a probe GET, means it is up). Give up after ~30s.
echo "waiting for hiagent serve on ${ENDPOINT} (pid ${SERVE_PID}) ..."
serve_up=""
for _ in $(seq 1 60); do
    if ! kill -0 "${SERVE_PID}" 2>/dev/null; then
        echo "hiagent serve exited early; see ${OUT_DIR}/serve.log" >&2
        exit 1
    fi
    if curl -fsS -o /dev/null "${ENDPOINT}/episodes" 2>/dev/null \
        || curl -sS -o /dev/null "${ENDPOINT}/episodes" 2>/dev/null; then
        serve_up=1
        break
    fi
    sleep 0.5
done
if [ -z "${serve_up}" ]; then
    echo "hiagent serve did not accept connections on ${ENDPOINT} within ~30s;" \
         "see ${OUT_DIR}/serve.log" >&2
    exit 1
fi

# Score the suite against the serve. Identity is fixed here; endpoint is a location (-p endpoint=).
cmd=(hibench run "${SUITE}"
     --policy "${POLICY}"
     -p "agent=${AGENT}" -p "backend=${BACKEND}" -p "endpoint=${ENDPOINT}"
     --tasks "${TASKS}"
     --out "${OUT_DIR}/summary.json")
[ -n "${TRIALS}" ] && cmd+=(--trials "${TRIALS}")
[ -n "${MAX_STEPS}" ] && cmd+=(--max-steps "${MAX_STEPS}")

echo "+ ${cmd[*]}"
"${cmd[@]}"

echo "done; summary in ${OUT_DIR}/summary.json"
