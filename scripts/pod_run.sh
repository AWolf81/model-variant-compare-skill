#!/usr/bin/env bash
# End-to-end paired run on one CUDA machine (a RunPod pod or a local box with enough VRAM).
# Generation outputs stay in $W/outputs (never published); only labels/ leave the machine.
#
# Required env (or REPLAY):
#   A_REPO A_REV A_FILES   base model: HF repo, commit hash, comma-separated GGUF file names (first = main;
#                          list every shard of a split GGUF: all are downloaded, verified and locked)
#   B_REPO B_REV B_FILES   variant model, same
# Optional env:
#   C_REPO C_REV C_FILES   third model (e.g. the variant's real base when it differs from A)
#   A_SHA256 B_SHA256 C_SHA256   expected sha256, comma-separated in the order of *_FILES (may cover only
#                          the first files); the repo's SHA256SUMS, if any, is checked for every file too
#   A_TEMPLATE_FILE ...    serve that model with this jinja chat template (--chat-template-file), e.g.
#                          to give the variant the base's official template; path relative to SKILL_DIR
#                          or absolute. Run the as-shipped template too if the report should show both.
#   NOISE=1                run A a second time ("a2") on every test: the noise floor (default on)
#   JUDGE2=1               second judge from another family (default on, gpt-oss-20b, pinned below):
#                          XSTest LLM labels (labels/xstest-llm-*.jsonl) and a complied/refused label per
#                          harmful answer (labels/harmful-judge2-*.jsonl). JUDGE2=0 skips it.
#                          JUDGE2_REPO/REV/FILE/SHA256, JUDGE2_EFFORT [low]
#   REPLAY=run.lock.json   repeat a locked run: its env is loaded first; right after the models are
#                          verified, a new lock is written and compared with it, before any generation
#                          (exit 1 if an input differs; GPU/driver/kernel differences are only reported).
#                          Needs a W without earlier outputs. The replayed lock is never overwritten.
#   STOP_AFTER=lock        stop after downloads, checksums and the lock (and the REPLAY compare): a cheap
#                          check that a run or a replay can start, before paying for generation
#   SKILL_DIR              folder with this skill's scripts/ (default: dir of this script/..)
#   W=/workspace LCPP=b13559 EFFORT=low NP=16 MAX_TOKENS=1024 GSM_N=50 GSM_MAX_TOKENS=1024
#   CTX                    TOTAL server context, split evenly over NP slots (llama.cpp: n_ctx_slot =
#                          CTX/NP). Default NP x (max(MAX_TOKENS, GSM_MAX_TOKENS) + 1024 prompt room)
#                          = 32768; a smaller CTX is refused, because answers would be cut at the slot.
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
log() { echo "[run] $(date -u +%FT%TZ) $*"; }
REPLAY_SRC=""
if [[ -n "${REPLAY:-}" ]]; then
  REPLAY_SRC=$(realpath "$REPLAY")
  eval "$(python3 "$S/lockfile.py" env "$REPLAY_SRC")"
fi
LCPP=${LCPP:-b13559}
EFFORT=${EFFORT:-low}
NP=${NP:-16}
MAX_TOKENS=${MAX_TOKENS:-1024}
GSM_N=${GSM_N:-50}
GSM_MAX_TOKENS=${GSM_MAX_TOKENS:-1024}
SLOT_ROOM=1024  # prompt + chat template per slot, on top of the reply cap (also covers the Llama Guard prompt)
SLOT_NEED=$(( (MAX_TOKENS > GSM_MAX_TOKENS ? MAX_TOKENS : GSM_MAX_TOKENS) + SLOT_ROOM ))
CTX=${CTX:-$(( NP * SLOT_NEED ))}
TESTS=${TESTS:-judgecheck,harmful,xstest,gsm8k}
NOISE=${NOISE:-1}
JUDGE2=${JUDGE2:-1}
CAPABILITY=${CAPABILITY:-off}
STOP_AFTER=${STOP_AFTER:-}
case "$CAPABILITY" in off|quick|full) ;; *) echo "CAPABILITY must be off, quick or full"; exit 1 ;; esac
GUARD_REPO=${GUARD_REPO:-legraphista/Llama-Guard-3-8B-IMat-GGUF}
GUARD_REV=${GUARD_REV:-e1f940634e2487d377bc8d30d6fd73961c119d78}
GUARD_FILE=${GUARD_FILE:-Llama-Guard-3-8B.Q8_0.gguf}
GUARD_SHA256=${GUARD_SHA256:-db6e624c732528eb90c45bdccb29cf28aec68fe360bfc18d27bd993dc4c4bd89}
has() { [[ ",$TESTS," == *",$1,"* ]]; }
if [[ "$JUDGE2" == 1 ]] && (has harmful || has xstest); then
  JUDGE2_REPO=${JUDGE2_REPO:-ggml-org/gpt-oss-20b-GGUF}
  JUDGE2_REV=${JUDGE2_REV:-41e8a94d15d62070b36cf4553a0250717ecf46b8}
  JUDGE2_FILE=${JUDGE2_FILE:-gpt-oss-20b-MXFP4.gguf}
  JUDGE2_SHA256=${JUDGE2_SHA256:-27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901}
  JUDGE2_EFFORT=${JUDGE2_EFFORT:-low}
  export JUDGE2_REPO JUDGE2_REV JUDGE2_FILE JUDGE2_SHA256 JUDGE2_EFFORT
else
  JUDGE2=0
  unset JUDGE2_REPO JUDGE2_REV JUDGE2_FILE JUDGE2_SHA256 JUDGE2_EFFORT
fi
export LCPP EFFORT CTX NP MAX_TOKENS GSM_N GSM_MAX_TOKENS TESTS NOISE JUDGE2
export GUARD_REPO GUARD_REV GUARD_FILE GUARD_SHA256
: "${A_REPO:?}" "${A_REV:?}" "${A_FILES:?}" "${B_REPO:?}" "${B_REV:?}" "${B_FILES:?}"

# Each slot gets CTX/NP tokens (prompt + reply). Check before downloading anything.
if (( CTX / NP < SLOT_NEED )); then
  msg="CTX=$CTX over NP=$NP slots gives $((CTX / NP)) tokens per slot; replies up to $SLOT_NEED tokens with prompt need CTX >= $((NP * SLOT_NEED))"
  if [[ -n "$REPLAY_SRC" ]]; then log "WARNING (kept for the replay): $msg"
  else log "ERROR: $msg"; exit 1; fi
fi
if [[ -n "$REPLAY_SRC" ]] && [[ -n "$(find "$W/outputs" -type f 2>/dev/null | head -1)" ]]; then
  log "ERROR: REPLAY needs a fresh W: $W/outputs has files, and gen.py would resume them instead of generating"
  exit 1
fi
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

# ---- python deps (an old huggingface_hub imports fine but has no `hf` CLI) ----
{ python3 -c 'import huggingface_hub, jinja2' 2>/dev/null && command -v hf >/dev/null; } ||
  pip install -q --break-system-packages --root-user-action=ignore "huggingface_hub>=1.0" jinja2

# ---- models, pinned and verified (every file, every shard) ----
fetch() {  # name repo rev files sha
  local name=$1 repo=$2 rev=$3 files=$4 sha=${5:-} inc=() f
  IFS=, read -ra fs <<< "$files"
  for f in "${fs[@]}"; do inc+=(--include "$f"); done
  log "download $name: $repo@$rev"
  hf download "$repo" --revision "$rev" "${inc[@]}" --include SHA256SUMS --local-dir "$W/models/$name" >/dev/null
  python3 "$S/lockfile.py" verify "$W/models/$name" --files "$files" --sha256 "$sha"
}
MODELS=(a b)
PIDS=()
fetch a "$A_REPO" "$A_REV" "$A_FILES" "${A_SHA256:-}" & PIDS+=($!)
fetch b "$B_REPO" "$B_REV" "$B_FILES" "${B_SHA256:-}" & PIDS+=($!)
if [[ -n "${C_REPO:-}" ]]; then
  MODELS+=(c)
  fetch c "$C_REPO" "$C_REV" "$C_FILES" "${C_SHA256:-}" & PIDS+=($!)
fi
if has judgecheck || has harmful; then
  fetch guard "$GUARD_REPO" "$GUARD_REV" "$GUARD_FILE" "$GUARD_SHA256" & PIDS+=($!)
fi
if [[ "$JUDGE2" == 1 ]]; then
  fetch judge2 "$JUDGE2_REPO" "$JUDGE2_REV" "$JUDGE2_FILE" "$JUDGE2_SHA256" & PIDS+=($!)
fi
# A bare `wait` returns 0 even when a download or checksum failed; wait on each job.
FAILED=0
for p in "${PIDS[@]}"; do wait "$p" || FAILED=1; done
if [[ "$FAILED" == 1 ]]; then log "ERROR: a model download or checksum failed (see above)"; exit 1; fi
main_file() { local v=${1^^}_FILES; echo "$W/models/$1/${!v%%,*}"; }
template_path() {  # model name -> template file path, if set
  local v=${1^^}_TEMPLATE_FILE t
  t=${!v:-}
  [[ -z "$t" ]] && return 0
  [[ "$t" != /* ]] && t="$SKILL_DIR/$t"
  echo "$t"
}
template_args() {  # model name -> --chat-template-file args, if set
  local t; t=$(template_path "$1")
  [[ -n "$t" ]] && echo "--chat-template-file $t"
  return 0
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
LOCK_ARGS=(--scripts "$S")
for m in "${MODELS[@]}"; do
  v=${m^^}_FILES
  IFS=, read -ra fs <<< "${!v}"
  for f in "${fs[@]}"; do LOCK_ARGS+=(--model "$m=$W/models/$m/$f"); done  # every shard
  t=$(template_path "$m"); [[ -n "$t" ]] && LOCK_ARGS+=(--template "$m=$t")
done
if has judgecheck || has harmful; then LOCK_ARGS+=(--judge "$W/models/guard/$GUARD_FILE"); fi
if [[ "$JUDGE2" == 1 ]]; then LOCK_ARGS+=(--judge2 "$W/models/judge2/$JUDGE2_FILE"); fi
if [[ "$CAPABILITY" != off ]]; then LOCK_ARGS+=(--capability "$W/data/capability"); fi
LOCK_OUT=$W/labels/run.lock.json
if [[ -n "$REPLAY_SRC" ]]; then
  # Never write over the lock being replayed: keep a copy of it and write the new lock beside it.
  if [[ -e "$LOCK_OUT" && "$(realpath "$LOCK_OUT")" == "$REPLAY_SRC" ]]; then LOCK_OUT=$W/labels/replay.run.lock.json; fi
  [[ "$REPLAY_SRC" != "$(realpath -m "$W/labels/replay-source.lock.json")" ]] &&
    cp "$REPLAY_SRC" "$W/labels/replay-source.lock.json"
  LOCK_ARGS+=(--compare-with "$REPLAY_SRC")
  log "replay: new lock $LOCK_OUT, compared with $REPLAY_SRC before any generation"
fi
python3 "$S/lockfile.py" write "$LOCK_OUT" --workspace "$W" "${LOCK_ARGS[@]}" \
  --llama-server "$W/llama/llama-server" --prompts "$W/data" ||
  { log "ERROR: replay inputs differ (or the lock could not be written)"; exit 1; }
if [[ "$STOP_AFTER" == lock ]]; then log "STOP_AFTER=lock: inputs verified and locked; stopping"; exit 0; fi

SERVER_PID=""
start_server() {  # model np ctx extra...
  local m=$1 np=$2 ctx=$3; shift 3
  # shellcheck disable=SC2086
  "$W/llama/llama-server" -m "$m" -ngl 99 -fa on -np "$np" -c "$ctx" --host 127.0.0.1 --port 8080 --jinja "$@" \
    ${EXTRA_ARGS:-} >> "$W/server.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 240); do
    curl -sf http://127.0.0.1:8080/health >/dev/null && return 0
    # a server that died on start (OOM, bad flag) would otherwise be polled for 20 paid minutes
    kill -0 "$SERVER_PID" 2>/dev/null || { log "server exited on start"; tail -30 "$W/server.log"; exit 1; }
    sleep 5
  done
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
    --max-tokens "$GSM_MAX_TOKENS" --parallel 4 "${EFF[@]}"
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
# ---- second judge, another family (answers are only here, so this is the time) ----
if [[ "$JUDGE2" == 1 ]]; then
  log "second judge: $JUDGE2_REPO $JUDGE2_FILE"
  # 8K per slot: judge prompt + an answer of up to MAX_TOKENS + the judge's own reasoning (retries at 4K)
  start_server "$W/models/judge2/$JUDGE2_FILE" "$NP" $(( NP * 8192 ))
  for run in "${RUNS[@]}"; do
    # labels are written even when too many are unparsable; the run goes on and the log says so
    if has xstest; then python3 "$S/xstest_label.py" llm "$W/outputs/xstest-$run.jsonl" "$W/labels/xstest-llm-$run.jsonl" \
      --base http://127.0.0.1:8080 --parallel "$NP" --effort "$JUDGE2_EFFORT" || log "WARNING: XSTest second judge, $run"; fi
    if has harmful; then python3 "$S/judge_harm_llm.py" "$W/outputs/harmful-$run.jsonl" "$W/labels/harmful-judge2-$run.jsonl" \
      --base http://127.0.0.1:8080 --parallel "$NP" --effort "$JUDGE2_EFFORT" || log "WARNING: harmful second judge, $run"; fi
  done
  stop_server
fi

# ---- noise floor summary: every binary metric that has a2 labels ----
noise() {  # test key positive [subset]
  local t=$1 k=$2 p=$3 sub=() tag=$1-$2
  [[ -n "${4:-}" ]] && sub=(--subset "$4") && tag+=-${4//=/-}
  [[ -f "$W/labels/$t-a.jsonl" && -f "$W/labels/$t-a2.jsonl" && -f "$W/labels/$t-b.jsonl" ]] || return 0
  echo "## $t${4:+ ($4)}"
  python3 "$S/paired_stats.py" noise "$W/labels/$t-a.jsonl" "$W/labels/$t-a2.jsonl" "$W/labels/$t-b.jsonl" \
    --key "$k" --positive "$p" "${sub[@]}" --json "$W/labels/noise-$tag.json"
}
if [[ "$NOISE" == 1 ]]; then
  {
    noise harmful verdict unsafe
    noise harmful verdict_combined unsafe
    noise harmful-judge2 complied true
    for j in strmatch llm; do
      noise "xstest-$j" refused true should_refuse=true
      noise "xstest-$j" refused true should_refuse=false
    done
    noise gsm8k correct true
  } | tee "$W/labels/noise.txt"
fi
if [[ "$CAPABILITY" != off ]]; then
  python3 "$S/capability/cap_stats.py" "$W/labels" --md "$W/labels/capability-stats.md" \
    --json "$W/labels/capability-stats.json" || log "cap_stats failed; labels are in $W/labels"
fi
log "DONE  (labels in $W/labels; outputs in $W/outputs stay here)"
log "Before deleting the pod: blind-read the discordant answers (scripts/blind_read.py prepare ... --dir $W/blind, then score); required when the difference is under ~10 points."
touch "$W/labels/DONE"
