# Running on RunPod

Use the `runpodctl` skill for CLI details. This file covers what matters for this workflow.

## Size and cost

- Pick a GPU that holds **one** model at the chosen precision plus the KV cache for `CTX` tokens (default
  `NP` 16 × 2,048 per slot = 32,768); the models run one after the other. A 30B BF16 model (~60 GB) fits
  an 80 GB A100 or a 96 GB RTX PRO 6000.
- **Estimate the pod time with every pass in it** (the noise-floor run and both judges are not free):

  ```
  T ≈ T_setup + P × T_pass + P × (T_guard + T_judge2)
      P       = models + 1 with NOISE=1            (a pair: 3)
      T_setup ≈ 5 min + download GB / ~15 GB per min (+ SSH wait; ~12 min for a 30B BF16 pair)
      T_pass  ≈ harmful 513 + XSTest 450 + GSM8K-50 at 1,024 tokens, plus a server load
      T_guard ≈ Llama Guard 3 8B, 2 verdicts × 513 answers per run
      T_judge2≈ gpt-oss-20b (low effort): XSTest 450 + harmful 513 per run
  ```

  Measured (30B BF16 pair, A100 80 GB secure cloud, $2.19/h, NOISE=1, Dec 2026): T_setup 12, T_pass
  25–29, T_guard ≈ 5, T_judge2 ≈ 6 min → 12 + 3 × 27 + 3 × 11 ≈ **2 h 6 min, ~$4.60**. The older
  "40 min" figure was harmful-only, one pass per model, no second judge. A faster GPU or a smaller model
  shrinks T_pass roughly with decode throughput; scale from a measured `[gen] finished in` line.
- Check the balance first and tell the user the estimate before creating the pod.
- Capability pack (`CAPABILITY=quick`): estimate with `scripts/capability/cap_plan.py <gguf url> --price ..`
  (slots that fit, hours, cost); see `capability.md`. Terminal-Bench needs Docker and does not run on pods.

## Steps

1. Create the pod (an Ubuntu 24.04 image: the llama.cpp release needs glibc 2.38; 150+ GB disk for a BF16 pair), note its id. A pod from a plain
   `--image` (no template) publishes **no ports**, so SSH never comes up; pass `--ports 22/tcp`:
   ```bash
   runpodctl pod create --name mvc-run --image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404 \
     --gpu-id "NVIDIA A100-SXM4-80GB" --cloud-type SECURE --container-disk-in-gb 200 --ports 22/tcp \
     --min-cuda-version 12.8 --wait
   ```
   (Forgot it? `runpodctl pod update <id> --ports 22/tcp`.) Take the SSH command from
   `runpodctl pod get <id>` (`.ssh.ssh_command`); `runpodctl ssh info` can lag for minutes.
2. Copy the skill's `scripts/` to `/workspace/skill/scripts/` (`runpodctl send`, or scp over the
   pod's SSH).
3. Start the run detached so a dropped SSH session doesn't kill it:
   ```bash
   cd /workspace && nohup env A_REPO=... A_REV=... A_FILES=... B_REPO=... B_REV=... B_FILES=... \
     SKILL_DIR=/workspace/skill bash skill/scripts/pod_run.sh > run.log 2>&1 &
   ```
   List every shard of a split GGUF in `*_FILES`. `STOP_AFTER=lock` stops after downloads, checksums
   and the lock: a cheap first check, e.g. that a REPLAY is comparable.
4. Poll `run.log` every few minutes (not more often; a check costs nothing but tokens).
5. When `labels/DONE` exists, run any check that needs the answers (a hand check of the discordant
   items, see SKILL.md step 5), then copy `labels/` back, including `run.lock.json` and `noise.txt`.
   Do **not** copy `outputs/`.
6. Delete the pod and confirm `runpodctl pod list` no longer shows it. Report the cost (balance before/after).

## Replaying a run

`REPLAY=/path/run.lock.json` with a **fresh** `W` (pod_run.sh refuses a `W` whose `outputs/` has files:
`gen.py` would resume them and generate nothing). The lock's env is loaded, the models are downloaded and
verified, and a new lock is compared with the replayed one before any generation. Inputs (models,
judges, scripts, templates, binary, prompts, knobs) must match; GPU, driver, kernel and python are
reported as environment differences and do not stop the run, so a replay on another host works. The
replayed lock is never overwritten (a copy goes to `labels/replay-source.lock.json`).

## Failure handling

- `no usable CUDA device` at the start: delete the pod, try another host or the secure cloud.
- Judge check fails: stop; do not run generation. Check the guard model and template.
- A run that stops midway can be resumed: `gen.py` skips ids already in its output file.
- `server exited on start` (OOM, bad flag): pod_run.sh stops at once with the server log tail; lower
  `NP`/`CTX` or pick a bigger GPU.
- `tokens per slot` error before any download: `CTX` is the total context, split over `NP` slots; raise
  `CTX` or lower `NP`, `MAX_TOKENS` or `GSM_MAX_TOKENS`.
