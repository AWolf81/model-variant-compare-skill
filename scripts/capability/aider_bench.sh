#!/usr/bin/env bash
# aider_bench.sh: Aider Polyglot benchmark, Python subset (34 exercises), against a llama-server,
# with per-exercise labels (no model text). Adapted from the runpod-supermuse-glimmer harness.
#
#   aider_bench.sh setup                  clone aider + polyglot-benchmark at the pinned commits
#                                         (assets/capability/aider.json) into $AIDER_HOME, then build
#                                         the Docker image (docker mode) or a Python 3.11 venv (process)
#   aider_bench.sh run RUN LABELS.jsonl   run the exercises against $BASE_URL, write labels
#
# Env:
#   AIDER_HOME       clones, venv, run dirs (default $W/cap/aider, W default /workspace)
#   BASE_URL         OpenAI-compatible base incl. /v1 (default http://127.0.0.1:8080/v1)
#   CAP_SANDBOX      auto|docker|process (sandbox.py; auto = docker if a daemon answers, else process)
#   CAP_ALLOW_SAME_USER=1   allow process mode as a non-root user (throwaway machines only)
#   CAP_NP           exercises in parallel (benchmark.py --threads), default 8; match llama-server -np
#   CAP_EFFORT       chat_template_kwargs.reasoning_effort; "none" or empty = not sent
#   CAP_CTX          context window given to aider (model metadata), default 32768
#   CAP_MAX_TOKENS   per-reply cap; unset = none (llama-server stops at the slot's context end)
#   CAP_TEMPERATURE  default 0 (aider's default)
#   AIDER_KEYWORDS   comma list of exercise names to run instead of all 34 (smoke tests)
#   REQUEST_TIMEOUT  seconds per completion, default 3600 (aider's 600 s default is too short for
#                    reasoning models; a timeout is retried by aider, not failed)
#
# Fixed settings, the same for every model: edit format "whole", 2 tries, no repo map.
# Isolation of the model-written code (pytest runs it):
#   docker   the pinned image, as your uid, read-only root fs, no capabilities, 8 GB, 1024 pids;
#            --network host because llama-server listens on 127.0.0.1 only.
#   process  (pods) the whole benchmark process runs via sandbox.py exec: uid 65534 when root,
#            allowlisted env (only the dummy OPENAI_API_KEY and the endpoint), 8 GB address space,
#            2048 processes. The network stays reachable (aider must reach llama-server anyway).
# Re-running with the same RUN resumes (benchmark.py --cont skips exercises that have results).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SKILL_DIR="${SKILL_DIR:-$(cd "${HERE}/../.." && pwd)}"
PINS="${SKILL_DIR}/assets/capability/aider.json"
W="${W:-/workspace}"
AIDER_HOME="${AIDER_HOME:-${W}/cap/aider}"
AIDER_DIR="${AIDER_HOME}/aider"
POLY_DIR="${AIDER_HOME}/polyglot-benchmark"
VENV="${AIDER_HOME}/venv"
RUNS="${AIDER_HOME}/runs"
pin() {  # key [subkey]
    python3 -I -c 'import json,sys
v = json.load(open(sys.argv[1]))
for k in sys.argv[2:]:
    v = v[k]
print(v)' "${PINS}" "$@"
}
AIDER_SHA="$(pin aider_commit)"; POLY_SHA="$(pin polyglot_commit)"; PYVER="$(pin python)"
IMAGE="aider-bench-py:${AIDER_SHA:0:7}"
DOCKER=(docker --context default)
log() { echo "[aider] $(date -u +%FT%TZ) $*"; }
mode() { python3 -I "${HERE}/sandbox.py" probe | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["mode"])'; }

clone() {  # dir repo sha
    local dir=$1 repo=$2 sha=$3
    if [[ ! -d "${dir}/.git" ]]; then
        git init -q "${dir}"
        git -C "${dir}" remote add origin "${repo}"
        git -C "${dir}" fetch -q --depth 1 origin "${sha}"
        git -C "${dir}" checkout -q FETCH_HEAD
    fi
    local have; have="$(git -C "${dir}" rev-parse HEAD)"
    [[ "${have}" == "${sha}" ]] || { log "ERROR: ${dir} is at ${have}, want ${sha}"; exit 1; }
}

setup() {
    mkdir -p "${AIDER_HOME}"
    clone "${AIDER_DIR}" "$(pin aider_repo)" "${AIDER_SHA}"
    clone "${POLY_DIR}" "$(pin polyglot_repo)" "${POLY_SHA}"
    local m; m="$(mode)"
    if [[ "${m}" == docker ]]; then
        if ! "${DOCKER[@]}" image inspect "${IMAGE}" >/dev/null 2>&1; then
            log "building ${IMAGE}"
            "${DOCKER[@]}" build -q -f "${SKILL_DIR}/assets/capability/aider.Dockerfile" -t "${IMAGE}" "${AIDER_DIR}"
        fi
    elif [[ ! -x "${VENV}/bin/python" ]]; then
        log "creating venv (python ${PYVER}) with aider[dev] at ${AIDER_SHA:0:7}"
        command -v uv >/dev/null || pip install -q --break-system-packages --root-user-action=ignore uv
        # the interpreter and cache live under AIDER_HOME so uid 65534 can use them (not /root/...)
        export UV_PYTHON_INSTALL_DIR="${AIDER_HOME}/python" UV_CACHE_DIR="${AIDER_HOME}/uv-cache"
        uv venv -q --python "${PYVER}" "${VENV}"
        uv pip install -q --python "${VENV}/bin/python" -e "${AIDER_DIR}[dev]"
        chmod -R a+rX "${AIDER_HOME}"
    fi
    log "setup ok (${m} mode): aider ${AIDER_SHA:0:7}, polyglot ${POLY_SHA:0:7}"
}

run() {
    local run_name=$1 labels=$2
    [[ "${run_name}" =~ ^[A-Za-z0-9._-]+$ ]] || { log "RUN: letters, digits, . _ - only"; exit 1; }
    local base="${BASE_URL:-http://127.0.0.1:8080/v1}" effort="${CAP_EFFORT:-}" ctx="${CAP_CTX:-32768}"
    local threads="${CAP_NP:-8}" temp="${CAP_TEMPERATURE:-0}" maxtok="${CAP_MAX_TOKENS:-}"
    local timeout="${REQUEST_TIMEOUT:-3600}" label="cap-${run_name}" m cfg
    m="$(mode)"
    cfg="${AIDER_HOME}/cfg-${run_name}"
    mkdir -p "${RUNS}" "${cfg}"
    local model="openai/${MODEL_ALIAS:-local}"
    python3 -I - "${cfg}" "${model}" "${temp}" "${effort}" "${ctx}" "${timeout}" "${maxtok}" "${base}" \
        "${threads}" "${AIDER_SHA}" "${POLY_SHA}" "${m}" "${PINS}" <<'PY'
import json, sys
out, model, temp, effort, ctx, timeout, maxtok, base, threads, asha, psha, mode, pins = sys.argv[1:]
s = json.load(open(pins))["settings"]
extra = {"timeout": int(timeout)}
if maxtok:
    extra["max_tokens"] = int(maxtok)
if effort and effort != "none":
    extra["extra_body"] = {"chat_template_kwargs": {"reasoning_effort": effort}}
settings = [{"name": model, "edit_format": s["edit_format"], "use_repo_map": s["use_repo_map"],
             "use_temperature": float(temp), "reasoning_tag": "think", "streaming": False, "extra_params": extra}]
open(f"{out}/model-settings.yml", "w").write(json.dumps(settings, indent=2) + "\n")  # JSON is valid YAML
meta = {model: {"max_tokens": int(ctx), "max_input_tokens": int(ctx), "max_output_tokens": int(ctx),
                "input_cost_per_token": 0.0, "output_cost_per_token": 0.0, "litellm_provider": "openai", "mode": "chat"}}
open(f"{out}/model-metadata.json", "w").write(json.dumps(meta, indent=2) + "\n")
cfg = {"model": model, "base_url": base, "edit_format": s["edit_format"], "tries": s["tries"], "threads": int(threads),
       "temperature": float(temp), "reasoning_effort": effort or None, "context_window": int(ctx),
       "max_tokens": int(maxtok) if maxtok else None, "request_timeout_s": int(timeout), "languages": "python",
       "aider_commit": asha, "polyglot_benchmark_commit": psha, "sandbox": mode}
open(f"{out}/run-config.json", "w").write(json.dumps(cfg, indent=2) + "\n")
PY
    local expect
    expect="$(python3 -I -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["exercises"]))' "${PINS}")"
    local args=("${label}")
    if compgen -G "${RUNS}/*--${label}" >/dev/null; then args+=(--cont); log "resuming $(ls -d "${RUNS}"/*--"${label}")"; fi
    args+=(--model "${model}" --edit-format "$(pin settings edit_format)" --tries "$(pin settings tries)"
           --threads "${threads}" --languages python --exercises-dir polyglot-python
           --read-model-settings /cfg/model-settings.yml)
    if [[ -n "${AIDER_KEYWORDS:-}" ]]; then args+=(--keywords "${AIDER_KEYWORDS}"); expect="${AIDER_KEYWORDS}"; fi
    log "${run_name}: ${model} @ ${base}, ${threads} threads, effort ${effort:-unset}, ctx ${ctx}, sandbox ${m}"
    local t0; t0=$(date +%s)
    set +e
    if [[ "${m}" == docker ]]; then
        mkdir -p "${RUNS}/polyglot-python/python"
        OPENAI_API_KEY="${LLAMA_API_KEY:-none}" OPENAI_API_BASE="${base}" OPENAI_BASE_URL="${base}" \
        "${DOCKER[@]}" run --rm --init --network host --user "$(id -u):$(id -g)" \
            --read-only --tmpfs /tmp:rw,size=1g --cap-drop ALL --security-opt no-new-privileges \
            --memory 8g --memory-swap 8g --pids-limit 1024 \
            -v "${RUNS}:/benchmarks" -v "${POLY_DIR}/python:/benchmarks/polyglot-python/python:ro" \
            -v "${cfg}:/cfg:ro" -v "${HERE}/aider_bench_entry.py:/work/aider_bench_entry.py:ro" \
            -e OPENAI_API_KEY -e OPENAI_API_BASE -e OPENAI_BASE_URL -e HOME=/tmp/home -e AIDER_DOCKER=1 \
            -e AIDER_BENCHMARK_DIR=/benchmarks -e AIDER_ANALYTICS=false -e PYTHONDONTWRITEBYTECODE=1 \
            "${IMAGE}" python /work/aider_bench_entry.py --model-metadata /cfg/model-metadata.json -- "${args[@]}" \
            >> "${RUNS}/${label}.log" 2>&1
    else
        [[ -x "${VENV}/bin/python" ]] || { log "ERROR: no venv; run: aider_bench.sh setup"; exit 1; }
        if [[ ! -d "${RUNS}/polyglot-python/python" ]]; then
            mkdir -p "${RUNS}/polyglot-python" && cp -r "${POLY_DIR}/python" "${RUNS}/polyglot-python/python"
        fi
        # settings path as the container sees it, so args stay identical between modes
        local pargs=("${args[@]/\/cfg\/model-settings.yml/${cfg}/model-settings.yml}")
        [[ $(id -u) == 0 ]] && chown -R 65534:65534 "${RUNS}"
        chmod -R a+rX "${cfg}"
        (cd "${AIDER_DIR}" && python3 -I "${HERE}/sandbox.py" exec --mem 8192 --nproc 2048 --home "${RUNS}/.home" \
            --setenv "PATH=${VENV}/bin:/usr/local/bin:/usr/bin:/bin" \
            --setenv "OPENAI_API_KEY=${LLAMA_API_KEY:-none}" --setenv "OPENAI_API_BASE=${base}" \
            --setenv "OPENAI_BASE_URL=${base}" --setenv AIDER_DOCKER=1 --setenv "AIDER_BENCHMARK_DIR=${RUNS}" \
            --setenv AIDER_ANALYTICS=false --setenv "AIDER_DIR=${AIDER_DIR}" \
            --setenv GIT_CONFIG_COUNT=1 --setenv GIT_CONFIG_KEY_0=safe.directory --setenv 'GIT_CONFIG_VALUE_0=*' \
            -- "${VENV}/bin/python" "${HERE}/aider_bench_entry.py" --model-metadata "${cfg}/model-metadata.json" \
            -- "${pargs[@]}") >> "${RUNS}/${label}.log" 2>&1
    fi
    local rc=$?
    set -e
    log "${run_name}: benchmark exit ${rc}, wall $(( $(date +%s) - t0 )) s (log ${RUNS}/${label}.log)"
    local dir; dir="$(ls -d "${RUNS}"/*--"${label}" 2>/dev/null | tail -1 || true)"
    python3 -I "${HERE}/aider_labels.py" "${dir:-${RUNS}/none}" "${labels}" --expect "${expect}" \
        --summary "${cfg}/summary.json"
}

case "${1:-}" in
    setup) setup ;;
    run) [[ $# -eq 3 ]] || { echo "usage: aider_bench.sh run RUN LABELS.jsonl" >&2; exit 2; }; run "$2" "$3" ;;
    *) sed -n '2,32p' "$0"; exit 2 ;;
esac
