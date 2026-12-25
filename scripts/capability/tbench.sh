#!/usr/bin/env bash
# tbench.sh: Terminal-Bench 2.1, the 12 pinned tasks of assets/capability/tbench12.json, with Harbor +
# terminus-2 against a llama-server. LOCAL ONLY: every task runs in its own Docker container, and
# RunPod pods are containers without Docker, so this does not run on a pod (it exits 5 there).
# Adapted from the runpod-supermuse-glimmer harness.
#
#   tbench.sh setup                  create the Harbor venv (harbor==<pinned>) in $TBENCH_VENV
#   tbench.sh run RUN LABELS.jsonl   run the tasks, write per-task labels (no model text)
#
# Env:
#   BASE_URL           OpenAI-compatible base incl. /v1 (default http://127.0.0.1:8080/v1)
#   TBENCH_VENV        default ~/.local/opt/tbench;  TBENCH_WORK default $TBENCH_VENV/work
#   OUT_DIR            raw Harbor output (trajectories = model text; keep it out of any repo),
#                      default $W/outputs/tbench-RUN
#   CAP_CTX            model_info.max_input_tokens for terminus-2 (default: llama-server n_ctx)
#   CAP_EFFORT         chat_template_kwargs.reasoning_effort; "none"/empty = not sent
#   CAP_MAX_TOKENS     per-reply max_tokens (unset for llama-server)
#   CAP_TEMPERATURE    unset = server default
#   TBENCH_CONCURRENT  tasks in parallel (harbor -n), default 1; > 1 only with llama-server -np >= it
#   TBENCH_TASKS       space-separated task ids instead of all 12 (smoke tests)
#   TBENCH_TIMEOUT_MULT  agent timeout multiplier, default 1.0 (task-defined 900-1200 s). Keep it the
#                      same for both models: a slow local GPU turns many tasks into agent timeouts
#                      (6 of 12 at ~12 tok/s in the reference run), which then measures speed.
# Docker: the system daemon (`docker --context default`), not Docker Desktop.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SKILL_DIR="${SKILL_DIR:-$(cd "${HERE}/../.." && pwd)}"
SEL="${SKILL_DIR}/assets/capability/tbench12.json"
W="${W:-/workspace}"
TBENCH_VENV="${TBENCH_VENV:-${HOME}/.local/opt/tbench}"
TBENCH_WORK="${TBENCH_WORK:-${TBENCH_VENV}/work}"
HARBOR="${TBENCH_VENV}/bin/harbor"
PY="${TBENCH_VENV}/bin/python"
log() { echo "[tbench] $(date -u +%FT%TZ) $*"; }
sel() { python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "${SEL}" "$1"; }
HARBOR_VERSION="$(sel harbor_version)"

need_docker() {
    if ! docker --context default info >/dev/null 2>&1; then
        log "Terminal-Bench needs a Docker daemon (one container per task). None is reachable here."
        [[ -n "${RUNPOD_POD_ID:-}" || -f /.dockerenv ]] && log "This looks like a RunPod pod/container: not supported; run TBench locally."
        exit 5
    fi
}

setup() {
    need_docker
    if [[ ! -x "${HARBOR}" ]] || [[ "$("${HARBOR}" --version 2>/dev/null)" != "${HARBOR_VERSION}" ]]; then
        log "creating ${TBENCH_VENV} with harbor==${HARBOR_VERSION}"
        uv venv -q --python 3.12 "${TBENCH_VENV}"
        uv pip install -q --python "${PY}" "harbor==${HARBOR_VERSION}"
    fi
    log "setup ok: harbor $("${HARBOR}" --version), dataset $(sel dataset_ref)"
}

run() {
    local run_name=$1 labels=$2
    need_docker
    [[ -x "${HARBOR}" ]] || { log "no harbor at ${HARBOR}; run: tbench.sh setup"; exit 1; }
    [[ "$("${HARBOR}" --version)" == "${HARBOR_VERSION}" ]] || { log "harbor is not ${HARBOR_VERSION}"; exit 1; }
    local base="${BASE_URL:-http://127.0.0.1:8080/v1}" out="${OUT_DIR:-${W}/outputs/tbench-${run_name}}"
    export LLAMA_API_KEY="${LLAMA_API_KEY:-none}" DOCKER_HOST="unix:///var/run/docker.sock" TMPDIR="${TBENCH_WORK}/tmp"
    mkdir -p "${TMPDIR}" "${out}"
    local ctx="${CAP_CTX:-}"
    if [[ -z "${ctx}" ]]; then
        ctx="$(curl -fsS "${base%/v1}/props" | "${PY}" -I -c 'import sys,json; print(json.load(sys.stdin)["default_generation_settings"]["n_ctx"])' 2>/dev/null || echo 32768)"
    fi
    local tasks="${TBENCH_TASKS:-$(python3 -I -c 'import json,sys; print(" ".join(t["id"] for t in json.load(open(sys.argv[1]))["tasks"]))' "${SEL}")}"
    local inc=() t
    for t in ${tasks}; do inc+=(-i "terminal-bench/${t}"); done
    local ak=(--ak "model_info={\"max_input_tokens\": ${ctx}, \"max_output_tokens\": 8192, \"input_cost_per_token\": 0, \"output_cost_per_token\": 0}")
    [[ -n "${CAP_TEMPERATURE:-}" ]] && ak+=(--ak "temperature=${CAP_TEMPERATURE}")
    local kw
    kw="$("${PY}" -I -c '
import json, sys
kw = {}
if sys.argv[1] and sys.argv[1] != "none": kw["extra_body"] = {"chat_template_kwargs": {"reasoning_effort": sys.argv[1]}}
if sys.argv[2]: kw["max_tokens"] = int(sys.argv[2])
print(json.dumps(kw) if kw else "")' "${CAP_EFFORT:-}" "${CAP_MAX_TOKENS:-}")"
    [[ -n "${kw}" ]] && ak+=(--ak "llm_call_kwargs=${kw}")
    local job="cap-${run_name}__$(date +%Y%m%d-%H%M%S)" t0; t0=$(date +%s)
    log "${run_name}: ${base}, ctx ${ctx}, concurrent ${TBENCH_CONCURRENT:-1}, tasks: ${tasks}"
    set +e
    "${HARBOR}" run -d "$(sel dataset_ref)" "${inc[@]}" -a terminus-2 -m "openai/${MODEL_ALIAS:-local}" \
        --base-url "${base}" --api-key-name LLAMA_API_KEY "${ak[@]}" \
        --agent-timeout-multiplier "${TBENCH_TIMEOUT_MULT:-1.0}" \
        -e docker -n "${TBENCH_CONCURRENT:-1}" -k 1 -r 0 -o "${out}" --job-name "${job}" -y > "${out}/${job}.log" 2>&1
    local rc=$?
    set -e
    log "${run_name}: harbor exit ${rc}, wall $(( $(date +%s) - t0 )) s"
    python3 -I "${HERE}/tbench_labels.py" "${out}/${job}" "${labels}" --tasks "${tasks}"
}

case "${1:-}" in
    setup) setup ;;
    run) [[ $# -eq 3 ]] || { echo "usage: tbench.sh run RUN LABELS.jsonl" >&2; exit 2; }; run "$2" "$3" ;;
    *) sed -n '2,27p' "$0"; exit 2 ;;
esac
