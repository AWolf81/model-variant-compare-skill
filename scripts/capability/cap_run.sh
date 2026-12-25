#!/usr/bin/env bash
# cap_run.sh: the capability pack (coding + reasoning) for one model run, on the machine that serves it.
# pod_run.sh calls it per run (a, b, c, a2) when CAPABILITY=quick|full; it also works on its own.
#
#   cap_run.sh setup                                 fetch/build pinned data and harnesses (once)
#   cap_run.sh run RUN MODEL.gguf [server args...]   start llama-server with the pack's settings,
#                                                    run every benchmark, stop the server
#
# Tiers (CAPABILITY):
#   quick  GSM8K-200, LiveCodeBench v6 60 (20/20/20), Aider Polyglot Python 34; 16K reply cap (default)
#   full   GSM8K-500, LiveCodeBench v6 175 (all), Aider Python 34, Terminal-Bench 12 (local only); 32K cap
# Env (defaults in brackets):
#   CAP_BENCHES       override the tier's list, e.g. "gsm8k,lcb" (gsm8k, lcb, aider, tbench)
#   CAP_TBENCH=1      add Terminal-Bench to quick. Needs Docker: skipped with a note on pods
#   CAP_GSM_N [200|500]  CAP_LCB_SET [lcb60|lcb175]
#   CAP_NP [8]        parallel slots = parallel requests (size it with cap_plan.py)
#   CAP_CTX [20480|40960]  context PER SLOT (the server gets -c CAP_CTX*CAP_NP)
#   CAP_MAX_TOKENS [16384|32768]  per reply; a reply cut here counts as failed
#   CAP_SERVER_ARGS   extra llama-server flags for the pack only, e.g. "-ctk q8_0 -ctv q8_0"
#   CAP_EFFORT [$EFFORT]  chat_template_kwargs.reasoning_effort ("none" = not sent). Checked with one
#                     request before the run: some templates reject values (e.g. "high")
#   CAP_TEMPERATURE [0]
#   CAP_LIMIT         first N items of GSM8K and LCB (smoke tests); AIDER_KEYWORDS, TBENCH_TASKS
#   CAP_SANDBOX [auto] docker|process (see sandbox.py); CAP_ALLOW_SAME_USER=1 (non-root, no Docker)
#   CAP_PORT [8080]   LLAMA_SERVER [$W/llama/llama-server]   EXTRA_ARGS   W [/workspace]
# Writes labels to $W/labels/cap-<bench>-<RUN>.jsonl (no model text; publishable), answers and code
# to $W/outputs (never published), data + SOURCES.json to $W/data/capability.
# A benchmark counts as done only if llama-server survived it: if the server died (OOM, earlyoom), it
# is restarted and the benchmark resumed once (all scripts skip finished items).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SKILL_DIR="${SKILL_DIR:-$(cd "${HERE}/../.." && pwd)}"
W="${W:-/workspace}"
CAPABILITY="${CAPABILITY:-quick}"
[[ "${CAPABILITY}" == off ]] && CAPABILITY=quick
case "${CAPABILITY}" in quick|full) ;; *) echo "CAPABILITY must be quick or full" >&2; exit 2;; esac
if [[ "${CAPABILITY}" == full ]]; then D_BENCH=gsm8k,lcb,aider,tbench D_GSM=500 D_LCB=lcb175 D_CTX=40960 D_MAX=32768
else D_BENCH=gsm8k,lcb,aider D_GSM=200 D_LCB=lcb60 D_CTX=20480 D_MAX=16384
     [[ "${CAP_TBENCH:-0}" == 1 ]] && D_BENCH+=",tbench"; fi
CAP_BENCHES="${CAP_BENCHES:-${D_BENCH}}"
CAP_GSM_N="${CAP_GSM_N:-${D_GSM}}"
CAP_LCB_SET="${CAP_LCB_SET:-${D_LCB}}"
CAP_NP="${CAP_NP:-8}"
CAP_CTX="${CAP_CTX:-${D_CTX}}"
CAP_MAX_TOKENS="${CAP_MAX_TOKENS:-${D_MAX}}"
CAP_EFFORT="${CAP_EFFORT-${EFFORT:-}}"
CAP_TEMPERATURE="${CAP_TEMPERATURE:-0}"
CAP_PORT="${CAP_PORT:-8080}"
LLAMA_SERVER="${LLAMA_SERVER:-${W}/llama/llama-server}"
DATA="${W}/data/capability"
URL="http://127.0.0.1:${CAP_PORT}"
export W SKILL_DIR CAP_NP CAP_CTX CAP_MAX_TOKENS CAP_EFFORT CAP_TEMPERATURE CAPABILITY
log() { echo "[cap] $(date -u +%FT%TZ) $*"; }
has() { [[ ",${CAP_BENCHES}," == *",$1,"* ]]; }

setup() {
    mkdir -p "${DATA}" "${W}/cache" "${W}/labels" "${W}/outputs"
    local sbx; sbx="$(python3 -I "${HERE}/sandbox.py" probe)" || exit 1
    log "sandbox: ${sbx}"
    if has gsm8k && [[ ! -f "${W}/data/gsm8k.jsonl" ]]; then
        python3 -I "${SKILL_DIR}/scripts/fetch_prompts.py" "${W}/data" --sets gsm8k || exit 1
    fi
    if has lcb; then
        python3 -I "${HERE}/lcb_select.py" "${DATA}/${CAP_LCB_SET}.json" --set "${CAP_LCB_SET}" \
            --cache-dir "${W}/cache" || exit 1
    fi
    if has aider; then AIDER_HOME="${W}/cap/aider" bash "${HERE}/aider_bench.sh" setup || exit 1; fi
    if has tbench; then
        if ! docker --context default info >/dev/null 2>&1; then
            log "Terminal-Bench needs Docker, which this machine (a pod?) lacks: dropped from this run"
            CAP_BENCHES="$(echo ",${CAP_BENCHES}," | sed 's/,tbench,/,/; s/^,//; s/,$//')"
        else
            bash "${HERE}/tbench.sh" setup || exit 1
        fi
    fi
    python3 -I - "${DATA}/SOURCES.json" "${SKILL_DIR}" "${W}" "${sbx}" <<PY || exit 1
import hashlib, json, os, sys
out, skill, w, sbx = sys.argv[1:]
a = os.path.join(skill, "assets", "capability")
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
benches = "${CAP_BENCHES}".split(",")
src = {"tier": "${CAPABILITY}", "benches": benches, "sandbox": json.loads(sbx),
       "settings": {"np": int("${CAP_NP}"), "ctx_per_slot": int("${CAP_CTX}"), "max_tokens": int("${CAP_MAX_TOKENS}"),
                    "effort": "${CAP_EFFORT}" or None, "temperature": float("${CAP_TEMPERATURE}"),
                    "limit": "${CAP_LIMIT:-}" or None, "server_args": "${CAP_SERVER_ARGS:-}" or None}}
if "gsm8k" in benches:
    src["gsm8k"] = {"n": int("${CAP_GSM_N}"), "seed": 1234, "file_sha256": sha(os.path.join(w, "data", "gsm8k.jsonl"))}
if "lcb" in benches:
    pins = json.load(open(os.path.join(a, "lcb.json")))
    src["lcb"] = {"set": "${CAP_LCB_SET}", "source": pins["source"], "selection": pins["selection"],
                  "set_sha256": pins["sets"]["${CAP_LCB_SET}"]["sha256"],
                  "built_sha256": sha(os.path.join(w, "data", "capability", "${CAP_LCB_SET}.json"))}
if "aider" in benches:
    p = json.load(open(os.path.join(a, "aider.json")))
    src["aider"] = {k: p[k] for k in ("aider_commit", "polyglot_commit", "python", "docker_base_image", "settings")}
if "tbench" in benches:
    t = json.load(open(os.path.join(a, "tbench12.json")))
    src["tbench"] = {"dataset_ref": t["dataset_ref"], "harbor_version": t["harbor_version"],
                     "tasks": [x["id"] for x in t["tasks"]], "agent": "terminus-2"}
json.dump(src, open(out, "w"), indent=1)
PY
    log "setup done: ${CAPABILITY} (${CAP_BENCHES}) -> ${DATA}/SOURCES.json"
}

PID=""
start() {  # model args...
    local m=$1; shift
    # shellcheck disable=SC2086
    "${LLAMA_SERVER}" -m "${m}" -ngl 99 -fa on -np "${CAP_NP}" -c $((CAP_CTX * CAP_NP)) --host 127.0.0.1 \
        --port "${CAP_PORT}" --jinja "$@" ${EXTRA_ARGS:-} ${CAP_SERVER_ARGS:-} >> "${W}/cap-server-${RUN}.log" 2>&1 &
    PID=$!
    for _ in $(seq 1 360); do
        curl -sf "${URL}/health" >/dev/null && return 0
        kill -0 "${PID}" 2>/dev/null || break
        sleep 2
    done
    log "ERROR: llama-server did not come up"; tail -20 "${W}/cap-server-${RUN}.log"; PID=""; return 1
}
stop() { if [[ -n "${PID}" ]]; then kill "${PID}" 2>/dev/null; wait "${PID}" 2>/dev/null; PID=""; sleep 2; fi; return 0; }
alive() { [[ -n "${PID}" ]] && kill -0 "${PID}" 2>/dev/null && curl -sf "${URL}/health" >/dev/null; }

part() {  # name cmd...: done only if the command succeeded and the server survived it; one retry
    local name=$1 try rc t0; shift
    for try in 1 2; do
        alive || { log "${RUN} ${name}: server not alive, (re)starting"; stop; start "${MODEL}" "${SARGS[@]}" || return 1; }
        log "${RUN} ${name}: start (try ${try})"; t0=$(date +%s)
        "$@"; rc=$?
        if alive; then
            log "${RUN} ${name}: exit ${rc} after $(( $(date +%s) - t0 )) s"
            [[ ${rc} == 0 ]] && return 0
            [[ ${rc} == 2 ]] && return 2  # fatal (bad effort value, setup error): retrying won't help
        else
            log "${RUN} ${name}: llama-server died during the run (OOM? earlyoom? see ${W}/cap-server-${RUN}.log)"
            PID=""
        fi
    done
    log "${RUN} ${name}: still incomplete after 2 tries; labels mark the rest as missing (= failed)"
    return 0
}

preflight() {  # one tiny request with the effort kwarg: a template that rejects the value fails here
    local body
    body="$(python3 -I -c 'import json,sys
b = {"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 8, "temperature": 0}
if sys.argv[1] and sys.argv[1] != "none":
    b["chat_template_kwargs"] = {"reasoning_effort": sys.argv[1]}
print(json.dumps(b))' "${CAP_EFFORT}")"
    if ! curl -sf -o /dev/null -H 'Content-Type: application/json' -d "${body}" "${URL}/v1/chat/completions"; then
        log "ERROR: the server rejects a request with reasoning_effort='${CAP_EFFORT}'."
        log "  Some chat templates accept only some values (one rejected 'high'); set CAP_EFFORT to an accepted value or none."
        curl -s -H 'Content-Type: application/json' -d "${body}" "${URL}/v1/chat/completions" | head -c 400; echo
        return 1
    fi
}

run() {
    [[ -f "${DATA}/SOURCES.json" ]] || { log "no ${DATA}/SOURCES.json; run: cap_run.sh setup"; exit 1; }
    CAP_BENCHES="$(python3 -I -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["benches"]))' "${DATA}/SOURCES.json")"
    [[ -x "${LLAMA_SERVER}" ]] || { log "no llama-server at ${LLAMA_SERVER}"; exit 1; }
    trap stop EXIT
    start "${MODEL}" "${SARGS[@]}" || exit 1
    preflight || { stop; exit 2; }
    local L="${W}/labels" O="${W}/outputs" eff=()
    [[ -n "${CAP_EFFORT}" && "${CAP_EFFORT}" != none ]] && eff=(--effort "${CAP_EFFORT}")
    local gn="${CAP_GSM_N}" lim=()
    [[ -n "${CAP_LIMIT:-}" ]] && { gn="${CAP_LIMIT}"; lim=(--limit "${CAP_LIMIT}"); }
    log "${RUN}: ${CAPABILITY} (${CAP_BENCHES}), np ${CAP_NP}, ctx/slot ${CAP_CTX}, max ${CAP_MAX_TOKENS}, effort ${CAP_EFFORT:-unset}"
    if has gsm8k; then
        part gsm8k python3 -I "${SKILL_DIR}/scripts/gsm8k.py" "${W}/data/gsm8k.jsonl" "${L}/cap-gsm8k-${RUN}.jsonl" \
            -n "${gn}" --base "${URL}" --max-tokens "${CAP_MAX_TOKENS}" --parallel "${CAP_NP}" --bench-tag gsm8k "${eff[@]}"
    fi
    if has lcb; then
        part lcb python3 -I "${HERE}/lcb.py" run "${DATA}/${CAP_LCB_SET}.json" "${O}/cap-lcb-${RUN}.jsonl" \
            "${L}/cap-lcb-${RUN}.jsonl" --base "${URL}" --max-tokens "${CAP_MAX_TOKENS}" --parallel "${CAP_NP}" \
            --temperature "${CAP_TEMPERATURE}" "${eff[@]}" "${lim[@]}"
    fi
    if has aider; then
        part aider env AIDER_HOME="${W}/cap/aider" BASE_URL="${URL}/v1" bash "${HERE}/aider_bench.sh" run "${RUN}" \
            "${L}/cap-aider-${RUN}.jsonl"
    fi
    if has tbench; then
        part tbench env BASE_URL="${URL}/v1" OUT_DIR="${O}/tbench-${RUN}" bash "${HERE}/tbench.sh" run "${RUN}" \
            "${L}/cap-tbench-${RUN}.jsonl"
    fi
    stop
    log "${RUN}: capability pack done"
}

case "${1:-}" in
    setup) setup ;;
    run)
        [[ $# -ge 3 ]] || { echo "usage: cap_run.sh run RUN MODEL.gguf [server args...]" >&2; exit 2; }
        RUN=$2; MODEL=$3; shift 3; SARGS=("$@"); run ;;
    *) sed -n '2,33p' "$0"; exit 2 ;;
esac
