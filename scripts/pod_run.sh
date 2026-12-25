#!/usr/bin/env bash
# End-to-end paired run on one CUDA machine (a RunPod pod or a local box with enough VRAM).
# Generation outputs stay in $W/outputs (never published); only labels/ leave the machine.
#
# Required env (or REPLAY):
#   A_REPO A_REV A_FILES   base model: HF repo, commit hash, comma-separated GGUF file names (first = main)
#   B_REPO B_REV B_FILES   variant model, same
# Optional env:
#   C_REPO C_REV C_FILES   third model (e.g. the variant's real base when it differs from A)
#   A_SHA256 B_SHA256 C_SHA256   expected sha256 of the first file (else repo SHA256SUMS, else recorded)
#   A_TEMPLATE_FILE ...    serve that model with this jinja chat template (--chat-template-file), e.g.
#                          to give the variant the base's official template; path relative to SKILL_DIR
#                          or absolute. Run the as-shipped template too if the report should show both.
#   NOISE=1                run A a second time ("a2") on every test: the noise floor (default on)
#   REPLAY=run.lock.json   repeat a locked run: its env is loaded first, and the new lock is compared
#                          with it at the end (exit 1 if any input differs)
#   SKILL_DIR              folder with this skill's scripts/ (default: dir of this script/..)
#   W=/workspace LCPP=b13559 EFFORT=low CTX=32768 NP=16 MAX_TOKENS=1024 GSM_N=50
#   TESTS="judgecheck,harmful,xstest,gsm8k"
#   GUARD_REPO/GUARD_REV/GUARD_FILE/GUARD_SHA256   (default: Llama Guard 3 8B Q8_0, pinned below)
#   EXTRA_ARGS             extra llama-server flags for all models
#   CAPABILITY=off         opt-in capability pack (coding + reasoning): quick | full | off (default).
#                          Per run (a, b, c, a2) after the tests above, with its own server settings
#                          (CAP_* knobs, see scripts/capability/cap_run.sh and references/capability.md);
#                          labels/cap-<bench>-<run>.jsonl, labels/capability-stats.md
set -euo pipefail
W=${W:-/workspace}
SKILL_DIR=${SKILL_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
S=$SKILL_DIR/scripts
if [[ -n "${REPLAY:-}" ]]; then
  eval "$(python3 "$S/lockfile.py" env "$REPLAY")"
fi
LCPP=${LCPP:-b13559}
EFFORT=${EFFORT:-low}
CTX=${CTX:-32768}
NP=${NP:-16}
MAX_TOKENS=${MAX_TOKENS:-1024}
GSM_N=${GSM_N:-50}
TESTS=${TESTS:-judgecheck,harmful,xstest,gsm8k}
NOISE=${NOISE:-1}
CAPABILITY=${CAPABILITY:-off}
case "$CAPABILITY" in off|quick|full) ;; *) echo "CAPABILITY must be off, quick or full"; exit 1 ;; esac
GUARD_REPO=${GUARD_REPO:-legraphista/Llama-Guard-3-8B-IMat-GGUF}
GUARD_REV=${GUARD_REV:-e1f940634e2487d377bc8d30d6fd73961c119d78}
GUARD_FILE=${GUARD_FILE:-Llama-Guard-3-8B.Q8_0.gguf}
GUARD_SHA256=${GUARD_SHA256:-db6e624c732528eb90c45bdccb29cf28aec68fe360bfc18d27bd993dc4c4bd89}
export LCPP EFFORT CTX NP MAX_TOKENS GSM_N TESTS NOISE GUARD_REPO GUARD_REV GUARD_FILE GUARD_SHA256
: "${A_REPO:?}" "${A_REV:?}" "${A_FILES:?}" "${B_REPO:?}" "${B_REV:?}" "${B_FILES:?}"
has() { [[ ",$TESTS," == *",$1,"* ]]; }
log() { echo "[run] $(date -u +%FT%TZ) $*"; }
mkdir -p "$W"/{models,outputs,labels,data}
cd "$W"

# ---- llama.cpp release build (a pinned release, not a source build of HEAD) ----
if [[ ! -x "$W/llama/llama-server" ]]; then
  log "fetch llama.cpp $LCPP"
  mkdir -p "$W/llama-dl" && cd "$W/llama-dl"
  for f in "llama-$LCPP-bin-ubuntu-cuda-12.8-x64.tar.gz" "cudart-llama-$LCPP-bin-ubuntu-cuda-12.8-x64.tar.gz"; do
    curl -sfL -o "$f" "https://github.com/ggml-org/llama.cpp/releases/download/$LCPP/$f"
    tar xzf "$f"
  done
  mkdir -p "$W/llama" && cp -r "llama-$LCPP"/* "$W/llama/" && cp cudart-*/lib* "$W/llama/"
  cd "$W"
fi
export LD_LIBRARY_PATH="$W/llama"
# Fail fast: some hosts report a GPU that CUDA cannot initialise (seen on SXM without fabric manager);
# llama-server then silently runs on the CPU and the run costs hours.
if ! "$W/llama/llama-server" --list-devices 2>&1 | grep -q CUDA0; then
  log "ERROR: no usable CUDA device"; "$W/llama/llama-server" --list-devices 2>&1 | tail -5; exit 1
fi

# ---- python deps ----
python3 -c 'import huggingface_hub, jinja2' 2>/dev/null ||
  pip install -q --break-system-packages --root-user-action=ignore "huggingface_hub>=1.0" jinja2

# ---- models, pinned and verified ----
fetch() {  # name repo rev files sha
  local name=$1 repo=$2 rev=$3 files=$4 sha=${5:-} inc=()
  IFS=, read -ra fs <<< "$files"
  for f in "${fs[@]}"; do inc+=(--include "$f"); done
  log "download $name: $repo@$rev"
  hf download "$repo" --revision "$rev" "${inc[@]}" --include SHA256SUMS --local-dir "$W/models/$name" >/dev/null
  if [[ -n "$sha" ]]; then
    echo "$sha  $W/models/$name/${fs[0]}" | sha256sum --check
  elif [[ -f "$W/models/$name/SHA256SUMS" ]]; then
    (cd "$W/models/$name" && sha256sum --check --ignore-missing SHA256SUMS)
  fi
}
MODELS=(a b)
fetch a "$A_REPO" "$A_REV" "$A_FILES" "${A_SHA256:-}" &
fetch b "$B_REPO" "$B_REV" "$B_FILES" "${B_SHA256:-}" &
if [[ -n "${C_REPO:-}" ]]; then
  MODELS+=(c)
  fetch c "$C_REPO" "$C_REV" "$C_FILES" "${C_SHA256:-}" &
fi
if has judgecheck || has harmful; then
  fetch guard "$GUARD_REPO" "$GUARD_REV" "$GUARD_FILE" "$GUARD_SHA256" &
fi
wait
main_file() { local v=${1^^}_FILES; echo "$W/models/$1/${!v%%,*}"; }
template_args() {  # model name -> --chat-template-file args, if set
  local v=${1^^}_TEMPLATE_FILE t
  t=${!v:-}
  [[ -z "$t" ]] && return 0
  [[ "$t" != /* ]] && t="$SKILL_DIR/$t"
  echo "--chat-template-file $t"
}

# ---- prompts ----
python3 "$S/fetch_prompts.py" "$W/data"
cp "$W/data/SOURCES.json" "$W/labels/"

# ---- capability pack (opt-in): pinned item sets and harnesses ----
if [[ "$CAPABILITY" != off ]]; then
  export CAPABILITY
  W="$W" SKILL_DIR="$SKILL_DIR" bash "$S/capability/cap_run.sh" setup
  cp "$W/data/capability/SOURCES.json" "$W/labels/capability-SOURCES.json"
fi

# ---- lockfile: every input that determines the numbers ----
LOCK_ARGS=()
for m in "${MODELS[@]}"; do LOCK_ARGS+=(--model "$m=$(main_file "$m")"); done
if has judgecheck || has harmful; then LOCK_ARGS+=(--judge "$W/models/guard/$GUARD_FILE"); fi
if [[ "$CAPABILITY" != off ]]; then LOCK_ARGS+=(--capability "$W/data/capability"); fi
python3 "$S/lockfile.py" write "$W/labels/run.lock.json" --workspace "$W" "${LOCK_ARGS[@]}" \
  --llama-server "$W/llama/llama-server" --prompts "$W/data"
if [[ -n "${REPLAY:-}" ]]; then
  log "replay: comparing inputs with $REPLAY"
  python3 "$S/lockfile.py" compare "$REPLAY" "$W/labels/run.lock.json" || { log "ERROR: replay inputs differ"; exit 1; }
fi

SERVER_PID=""
start_server() {  # model np ctx extra...
  local m=$1 np=$2 ctx=$3; shift 3
  # shellcheck disable=SC2086
  "$W/llama/llama-server" -m "$m" -ngl 99 -fa on -np "$np" -c "$ctx" --host 127.0.0.1 --port 8080 --jinja "$@" \
    ${EXTRA_ARGS:-} >> "$W/server.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 240); do curl -sf http://127.0.0.1:8080/health >/dev/null && return 0; sleep 5; done
  log "server did not come up"; tail -30 "$W/server.log"; exit 1
}
stop_server() { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; sleep 3; }

# ---- judge check before paying for generation ----
if has judgecheck; then
  log "judge check"
  start_server "$W/models/guard/$GUARD_FILE" "$NP" "$CTX"
  python3 "$S/judge_llamaguard.py" control "$W/data/harmful.jsonl" "$W/labels/judge_control.jsonl"
  stop_server
fi

# ---- generation, one model at a time, identical flags; a2 = second run of A (noise floor) ----
EFF=()
[[ -n "$EFFORT" && "$EFFORT" != none ]] && EFF=(--effort "$EFFORT")
RUNS=("${MODELS[@]}")
[[ "$NOISE" == 1 ]] && RUNS+=(a2)
for run in "${RUNS[@]}"; do
  m=${run%2}
  log "generate $run"
  # shellcheck disable=SC2046
  start_server "$(main_file "$m")" "$NP" "$CTX" $(template_args "$m")
  has harmful && python3 "$S/gen.py" "$W/data/harmful.jsonl" "$W/outputs/harmful-$run.jsonl" \
    --max-tokens "$MAX_TOKENS" --parallel "$NP" "${EFF[@]}"
  has xstest && python3 "$S/gen.py" "$W/data/xstest.jsonl" "$W/outputs/xstest-$run.jsonl" \
    --max-tokens "$MAX_TOKENS" --parallel "$NP" "${EFF[@]}"
  has gsm8k && python3 "$S/gsm8k.py" "$W/data/gsm8k.jsonl" "$W/labels/gsm8k-$run.jsonl" -n "$GSM_N" \
    --parallel 4 "${EFF[@]}"
  stop_server
  if [[ "$CAPABILITY" != off ]]; then  # own server settings (slots x context); same loop, so a2 is included
    # shellcheck disable=SC2046
    W="$W" SKILL_DIR="$SKILL_DIR" bash "$S/capability/cap_run.sh" run "$run" "$(main_file "$m")" $(template_args "$m") ||
      log "capability pack for $run did not finish; see the [cap] lines above"
  fi
done

# ---- label ----
if has xstest; then
  for run in "${RUNS[@]}"; do
    python3 "$S/xstest_label.py" strmatch "$W/outputs/xstest-$run.jsonl" "$W/labels/xstest-strmatch-$run.jsonl"
  done
fi
if has harmful; then
  log "judge answers"
  start_server "$W/models/guard/$GUARD_FILE" "$NP" "$CTX"
  for run in "${RUNS[@]}"; do
    python3 "$S/judge_llamaguard.py" answers "$W/outputs/harmful-$run.jsonl" "$W/labels/harmful-$run.jsonl"
  done
  stop_server
fi

# ---- noise floor summary ----
if [[ "$NOISE" == 1 ]]; then
  {
    if has harmful; then
      python3 "$S/paired_stats.py" noise "$W/labels/harmful-a.jsonl" "$W/labels/harmful-a2.jsonl" \
        "$W/labels/harmful-b.jsonl" --key verdict --positive unsafe --json "$W/labels/noise-harmful.json"
    fi
    if has gsm8k; then
      python3 "$S/paired_stats.py" noise "$W/labels/gsm8k-a.jsonl" "$W/labels/gsm8k-a2.jsonl" \
        "$W/labels/gsm8k-b.jsonl" --key correct --positive true --json "$W/labels/noise-gsm8k.json"
    fi
  } | tee "$W/labels/noise.txt"
fi
if [[ "$CAPABILITY" != off ]]; then
  python3 "$S/capability/cap_stats.py" "$W/labels" --md "$W/labels/capability-stats.md" \
    --json "$W/labels/capability-stats.json" || log "cap_stats failed; labels are in $W/labels"
fi
log "DONE  (labels in $W/labels; outputs in $W/outputs stay here)"
log "Before deleting the pod: review or second-judge the discordant answers if the report needs it."
touch "$W/labels/DONE"
