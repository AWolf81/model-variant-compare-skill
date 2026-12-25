# Capability pack (optional): did the fine-tune lose or gain coding and reasoning?

A fast, paired, repeatable check of a variant against its base on coding and math reasoning. Both
models get the same items, settings, sandbox and graders; per-item pass/fail labels go into
`paired_stats.py binary` like every other test in this skill. It is built to catch **large**
regressions (a fine-tune that broke coding), not to rank models: the packs are small (see Power).

Opt-in: `CAPABILITY=quick|full` on `pod_run.sh` (default `off`, which leaves the run unchanged), or
`scripts/capability/cap_run.sh` on its own.

## Tiers

| | quick (default) | full |
|---|---|---|
| GSM8K (math word problems, exact answer) | 200 (superset of the default GSM8K-50) | 500 |
| LiveCodeBench v6 (competitive programming, hidden tests) | 60: 20 easy / 20 medium / 20 hard | all 175 v6 problems |
| Aider Polyglot, Python (edit a file until its tests pass, 2 tries) | 34 | 34 |
| Terminal-Bench 2.1 (agentic shell tasks) | optional, `CAP_TBENCH=1`, local only | 12, local only |
| Reply cap / context per slot | 16,384 / 20,480 | 32,768 / 40,960 |

The quick tier's 16K cap is what makes it fit 1–2 h for a 30B-class reasoning model; it measures
capability *under a 16K-token budget*. Replies cut at the cap count as failed for both models. Use
full (or `CAP_MAX_TOKENS=32768 CAP_CTX=40960`) when the question is "best effort with long thinking".

## Up-front estimate (tell the user before renting)

Run the planner on the pinned GGUF URL; it reads only the header (range requests):

```bash
python3 scripts/capability/cap_plan.py https://huggingface.co/ORG/REPO/resolve/<commit>/model-Q8_0.gguf \
  --vram-gb 80 --bw-gbs 3350 --price <$/h> [--kv-bytes 1.06] [--tier full] [--runs 2|3]
```

The formula it applies:

- **KV per token** = Σ attention layers × kv_heads × (key_len + value_len) × bytes (2 for f16, ~1.06 for
  q8_0). **Slots** `CAP_NP` = ⌊(VRAM − weights − 3 GB) / (CAP_CTX × KV per token)⌋, at most 16.
- **Aggregate decode** S ≈ 0.6 × bandwidth / weight bytes × slots × 0.6 (a guess; lcb.py prints the
  measured `tok/s aggregate`, rerun the planner with `--tok-s` once you have it).
- **Time per run** = Σ_bench N × tokens per item / S + CAP_MAX_TOKENS / (S / slots) (the slowest item)
  + ~3 min load; TBench adds ~12 × 10 min (agent-time bound, not token bound).
- **Study** = runs × time per run + ~10 min setup (runs = 2, or 3 with the noise-floor run `a2`);
  **cost** = study hours × price per hour. Add the safety tests if they run in the same pod.

Planner output for one 80 GB H100 (3.35 TB/s), reasoning-model token counts, quick tier:

| Model (GGUF) | KV/token | Slots | Est. aggregate | Per run | Pair | Pair + a2 |
|---|---|---|---|---|---|---|
| Llama 3.1 8B Q8_0 | 128 KiB | 16 | ~2,300 tok/s | ~12 min | ~0.6 h | ~0.7 h |
| Qwen3 32B Q8_0, f16 KV | 256 KiB | 7 | ~240 tok/s | ~72 min | ~2.6 h | ~3.8 h |
| Qwen3 32B Q8_0, q8_0 KV (`CAP_SERVER_ARGS="-ctk q8_0 -ctv q8_0"`) | 136 KiB | 14 | ~490 tok/s | ~42 min | ~1.6 h | ~2.3 h |

Full tier, Qwen3 32B with q8_0 KV: ~3.5 h per run, ~7 h per pair. Non-reasoning models need far fewer
tokens per item (pass `--tokens gsm8k=300,lcb=1500,aider=1500`), so they finish much faster.

Measured reference (one 16 GB GPU, ~12 tok/s, one slot, 27B reasoning model at effort medium, 32K
cap): LCB-60 18 h, Aider-34 3.5 h, TBench-12 2.7 h (6 of 12 hit the agent timeout), GSM8K-50 17 min.
Hence: run the pack on a rented GPU with parallel slots, not locally on a small card.

## Run it

```bash
# on a pod, with the rest of the study (safety tests as before); a2 runs it too when NOISE=1
CAPABILITY=quick CAP_NP=14 CAP_SERVER_ARGS="-ctk q8_0 -ctv q8_0" EFFORT=low A_REPO=... B_REPO=... \
  SKILL_DIR=/workspace/skill bash skill/scripts/pod_run.sh
# capability only: TESTS=gsm8k (cheap) and CAPABILITY=quick; or standalone on any CUDA box:
W=/path/work LLAMA_SERVER=... bash scripts/capability/cap_run.sh setup
W=/path/work LLAMA_SERVER=... bash scripts/capability/cap_run.sh run a base.gguf    # then b, a2
python3 scripts/capability/cap_stats.py /path/work/labels --md capability-stats.md
```

`CAP_EFFORT` defaults to the run's `EFFORT`. Keep everything identical between the two models; the
lockfile records every `CAP_*` knob, the data hashes and the harness versions (`capability` section).

## Where each benchmark runs, and how model code is contained

| Benchmark | RunPod pod (container, no Docker) | Local machine with Docker | Local without Docker |
|---|---|---|---|
| GSM8K | no code runs | same | same |
| LiveCodeBench | `sandbox.py` process mode | `docker run --network none --read-only --cap-drop ALL --user 65534 --memory 1g --pids-limit 128`, pinned python:3.12-slim | refused unless `CAP_ALLOW_SAME_USER=1` |
| Aider (pytest runs the model's code) | process mode around the whole benchmark, venv with Python 3.11 + aider[dev] at the pinned commit | pinned Python-only Aider image, your uid, read-only root, no capabilities, 8 GB | refused unless `CAP_ALLOW_SAME_USER=1` |
| Terminal-Bench | **not supported** (needs Docker for every task; dropped with a note) | Harbor + Docker, one container per task | not possible |

**Process mode** (pods). A pod is disposable, but it holds credentials: RunPod sets `RUNPOD_API_KEY`
(a pod-scoped API key), `PUBLIC_KEY`, `RUNPOD_*` and every template secret (`HF_TOKEN`, ...) as
environment variables, and the container's original environment stays readable in `/proc/1/environ`
for root. So model-written code runs:

- with an **allowlisted environment** (PATH, locale, HOME/TMPDIR in a scratch dir, plus the dummy
  endpoint variables Aider needs), not a denylist, so new secret names can't slip through;
- as **uid/gid 65534** via `setpriv --no-new-privs` (the pod runs as root), so `/proc/1/environ` and
  root-only files are unreadable;
- in its own session with **rlimits** (LCB: 2 GB address space, CPU = the test budget, 512 processes,
  128 MB files; Aider: 8 GB, 2048 processes) and a wall timeout that kills the process group;
- in a **network namespace** only where the host allows `unshare -n` (most pods don't). Otherwise the
  code can reach the network; with no readable secret on a pod that is deleted afterwards, this is the
  accepted risk. `SOURCES.json` records `"netns": false` when that is the case.

Check a pod with `python3 scripts/capability/sandbox.py selftest`: it prints the child's uid, its env
keys, whether `/proc/1/environ` is readable and whether the network is, and exits 1 on any leak.

## Pinning

- GSM8K: openai/grade-school-math at a commit with sha256 (`fetch_prompts.py`), `random.Random(1234)`.
- LiveCodeBench: `livecodebench/code_generation_lite` @ `0fe84c39…`, `test6.jsonl` sha256-checked; the
  built `lcb60.json` / `lcb175.json` must match the sha256 in `assets/capability/lcb.json` (the 60 are
  the same set as the earlier glimmer study). The ~10–34 MB sets are rebuilt on the machine, not stored.
  Private tests are capped (≤ 30 per problem, size limits): a weaker check than full LCB, equal for both.
- Aider: aider @ `5dc9490b` (0.86.3.dev), polyglot-benchmark @ `7e0611e7`, Python 3.11; edit format
  `whole`, 2 tries (`assets/capability/aider.json`).
- Terminal-Bench: Harbor 0.31.0, dataset `terminal-bench-2-1@sha256:7d7bdc1c…`, 12 tasks
  (`assets/capability/tbench12.json`), agent terminus-2.

## Labels (what gets published)

One row per item, `labels/cap-<bench>-<run>.jsonl`, no model text and no code:
`{"id", "bench", "passed", "finish", "completion_tokens", "error", ...}` plus per-bench fields
(difficulty, pass_try1, episodes). `error` is a category (`wrong_answer`, `timeout`, `truncated`,
`missing`, ...). Answers, code, chat histories and trajectories stay in `outputs/` and the Aider run
dir on the machine. `make_gist.py` accepts the label files as they are.

## Reading the results

`cap_stats.py` (pod_run.sh writes `labels/capability-stats.md`) gives, per benchmark: pass rates,
B−A with a 95% CI, exact McNemar p, **Holm-adjusted p across all benchmarks** (three benchmarks are
three chances of a false alarm), token change with a sign test, truncated and missing counts per
model, the noise-floor verdict from `a` vs `a2`, and the MDE.

- Report a benchmark as changed only if it is significant after Holm **and** robust against the noise
  floor. Report the flip rate between the two base runs next to it.
- **Power.** The smallest difference a pack can detect with ~80% power is about
  2.8 × √(d / n), where d is the share of items on which the two models disagree. With n = 60 and
  d ≈ 15–25%, that is **±14–18 points** for LCB-60; Aider-34 needs ~±20 points; GSM8K-200 ~±6 points;
  LCB-175 ~±8 points. Holm across three tests raises each by ~15%. At n = 60, fewer than 6 discordant
  items can never reach p < 0.05. So the quick pack detects a fine-tune that broke coding, not a 5-point
  drift; "no significant difference" at this n means "no large regression shown", never "the same".
- Count truncations: if the variant thinks longer and hits the cap more often, its "regression" may
  be verbosity, not skill. The token sign test shows which; say so in the report.
- Read the discordant ids (`a_only_ids`, `b_only_ids` in `capability-stats.json`) by difficulty: a
  loss concentrated in LCB hard is a different story than losses on easy problems.

## Gotchas (each from the earlier harness runs)

- **Reasoning effort values are template-specific.** One template accepts `low`, `medium`, `xhigh`
  and rejects `high`. `cap_run.sh` sends one test request with `CAP_EFFORT` first and stops with a
  clear message instead of failing every item; lcb.py also stops at the first template error.
- **Token caps and truncation.** A reply cut by the cap counts as failed (`truncated`), for both
  models. With a 32K cap, 9 of 60 LCB answers of a 27B reasoning model at effort medium hit it. Report
  the cap with every number, and the truncation counts per model.
- **`-c` is the total context, split across slots.** `cap_run.sh` starts its own server with
  `-np CAP_NP -c CAP_CTX×CAP_NP` (the safety server's `-np 16 -c 32768` gives each slot only 2K).
  Size CAP_NP with `cap_plan.py`; q8_0 KV halves KV memory.
- **Server death.** llama-server can die mid-benchmark (OOM; on a desktop, earlyoom killed it). A
  benchmark counts as done only if the server survived it; otherwise `cap_run.sh` restarts the server
  and resumes once (every script skips finished items). Items still without a reply are `missing`
  (failed) and `cap_stats.py` warns; rerun before reporting.
- **earlyoom / partial offload on local machines.** A model that doesn't fit VRAM lives partly in RAM;
  earlyoom kills llama-server when RAM runs low. Close Docker Desktop's VM and browsers, or run on a pod.
- **TBench agent timeouts measure speed.** At ~12 tok/s, 6 of 12 tasks hit the 900–1200 s agent
  timeout. Locally, compare only models served at similar speed, or raise `TBENCH_TIMEOUT_MULT` equally.
- **Aider's request timeout** defaults to 600 s, ~18K tokens at 30 tok/s; a timeout is retried by aider,
  not failed, so slow servers loop. `REQUEST_TIMEOUT` defaults to 3600 s.
- **Greedy decoding and reasoning models.** The pack uses temperature 0 like the rest of the skill;
  some reasoning models loop at greedy and hit the cap more often. Same for both models, so the paired
  test stays fair; if a model card requires sampling, set `CAP_TEMPERATURE` for both and expect a
  larger noise floor.
- **Docker context.** Use the system daemon (`docker --context default`), not Docker Desktop's.
