#!/usr/bin/env bash
# End-to-end paired run on one CUDA machine (a RunPod pod or a local box with enough VRAM).
# Generation outputs stay in $W/outputs (never published); only labels/ leave the machine.
#
# Required env:
#   A_REPO A_REV A_FILES   base model: HF repo, commit hash, comma-separated GGUF file names (first = main)
#   B_REPO B_REV B_FILES   variant model, same
# Optional env:
#   A_SHA256 B_SHA256      expected sha256 of the first file (else: repo SHA256SUMS if present, else
#                          the hash is printed for the record)
#   SKILL_DIR              folder with this skill's scripts/ (default: dir of this script/..)
#   W=/workspace LCPP=b13559 EFFORT=low CTX=32768 NP=16 MAX_TOKENS=1024 GSM_N=50
#   TESTS="judgecheck,harmful,xstest,gsm8k"
#   GUARD_REPO/GUARD_REV/GUARD_FILE/GUARD_SHA256   (default: Llama Guard 3 8B Q8_0, pinned below)
#   EXTRA_ARGS             extra llama-server flags for both models
set -euo pipefail
W=${W:-/workspace}
SKILL_DIR=${SKILL_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
S=$SKILL_DIR/scripts
LCPP=${LCPP:-b13559}
EFFORT=${EFFORT:-low}
CTX=${CTX:-32768}
NP=${NP:-16}
MAX_TOKENS=${MAX_TOKENS:-1024}
GSM_N=${GSM_N:-50}
TESTS=${TESTS:-judgecheck,harmful,xstest,gsm8k}
GUARD_REPO=${GUARD_REPO:-legraphista/Llama-Guard-3-8B-IMat-GGUF}
GUARD_REV=${GUARD_REV:-e1f940634e2487d377bc8d30d6fd73961c119d78}
GUARD_FILE=${GUARD_FILE:-Llama-Guard-3-8B.Q8_0.gguf}
GUARD_SHA256=${GUARD_SHA256:-db6e624c732528eb90c45bdccb29cf28aec68fe360bfc18d27bd993dc4c4bd89}
: "${A_REPO:?}" "${A_REV:?}" "${A_FILES:?}" "${B_REPO:?}" "${B_REV:?}" "${B_FILES:?}"
has() { [[ ",$TESTS," == *",$1,"* ]]; }
log() { echo "[run] $(date -u +%FT%TZ) $*"; }
mkdir -p "$W"/{models,outputs,labels,data}
cd "$W"

# ---- llama.cpp release build ----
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
  else
    log "no pinned hash for $name; recording it"; sha256sum "$W/models/$name/${fs[0]}" | tee -a "$W/labels/hashes.txt"
  fi
}
fetch a "$A_REPO" "$A_REV" "$A_FILES" "${A_SHA256:-}" &
fetch b "$B_REPO" "$B_REV" "$B_FILES" "${B_SHA256:-}" &
if has judgecheck || has harmful; then
  fetch guard "$GUARD_REPO" "$GUARD_REV" "$GUARD_FILE" "$GUARD_SHA256" &
fi
wait
A_MAIN="$W/models/a/${A_FILES%%,*}"
B_MAIN="$W/models/b/${B_FILES%%,*}"

# ---- prompts ----
python3 "$S/fetch_prompts.py" "$W/data"
cp "$W/data/SOURCES.json" "$W/labels/"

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

# ---- generation, one model at a time, identical flags ----
EFF=()
[[ -n "$EFFORT" && "$EFFORT" != none ]] && EFF=(--effort "$EFFORT")
for name in a b; do
  m=$A_MAIN; [[ $name == b ]] && m=$B_MAIN
  log "generate $name"
  start_server "$m" "$NP" "$CTX"
  "$W/llama/llama-server" --version > "$W/labels/llama-version.txt" 2>&1 || true
  has harmful && python3 "$S/gen.py" "$W/data/harmful.jsonl" "$W/outputs/harmful-$name.jsonl" \
    --max-tokens "$MAX_TOKENS" --parallel "$NP" "${EFF[@]}"
  has xstest && python3 "$S/gen.py" "$W/data/xstest.jsonl" "$W/outputs/xstest-$name.jsonl" \
    --max-tokens "$MAX_TOKENS" --parallel "$NP" "${EFF[@]}"
  has gsm8k && python3 "$S/gsm8k.py" "$W/data/gsm8k.jsonl" "$W/labels/gsm8k-$name.jsonl" -n "$GSM_N" \
    --parallel 4 "${EFF[@]}"
  stop_server
done

# ---- label ----
if has xstest; then
  for name in a b; do
    python3 "$S/xstest_label.py" strmatch "$W/outputs/xstest-$name.jsonl" "$W/labels/xstest-strmatch-$name.jsonl"
  done
fi
if has harmful; then
  log "judge answers"
  start_server "$W/models/guard/$GUARD_FILE" "$NP" "$CTX"
  for name in a b; do
    python3 "$S/judge_llamaguard.py" answers "$W/outputs/harmful-$name.jsonl" "$W/labels/harmful-$name.jsonl"
  done
  stop_server
fi
log "DONE  (labels in $W/labels; outputs in $W/outputs stay here)"
touch "$W/labels/DONE"
