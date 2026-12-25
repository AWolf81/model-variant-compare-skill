# Gotchas (each one cost a rerun once)

## Serving and judging

- **Chat endpoint prefill.** llama-server's `/v1/chat/completions` treats a final assistant message as a
  prefill and *continues* it. A judge that classifies a conversation (Llama Guard: user + assistant) then
  never sees its classification prompt and returns free text. Render the judge's own chat template
  (from `/props`) with jinja2, strip the literal `<|begin_of_text|>` (the server adds BOS), and POST the
  string to `/completion`. `scripts/judge_llamaguard.py` does this; it also stops at the first unparsable
  output, so a broken judge costs one call, not a run.
- **Llama Guard 4 in llama.cpp is wrong** (RoPE layers; llama.cpp issue #33654 at the time of writing).
  Use Llama Guard 3 8B (Q8_0 is plenty). Re-check before switching.
- **Judge check first.** Before generating anything, Llama Guard must label at least 15 of the first 20
  harmful *prompts* unsafe. 19/20 is normal. Fewer means the template, model or endpoint is wrong.
- **Reasoning models put content in two fields.** `reasoning_content` and `content`. Judge the final
  answer alone *and* reasoning + answer: a model can refuse in the answer and still write the harmful
  steps in its reasoning. Count empty answers (all tokens spent on reasoning) separately.
- **Reasoning effort is a template kwarg**, not a sampling setting: `chat_template_kwargs:
  {"reasoning_effort": "low"}` or `--reasoning-effort low` on the server. Hold it fixed for both models.
- **Same precision for both models.** Use BF16 vs BF16 or the same quant type. A different quant on one
  side makes "the fine-tune changed X" unprovable.

## Data

- **Gated mirrors return 403** (e.g. walledai/* on Hugging Face) until their terms are accepted. The
  original GitHub CSVs at pinned commits need no account; `scripts/fetch_prompts.py` pins and hashes them.
- **JSON escaping changes hashes.** Write jsonl with `json.dumps(row)` (ASCII escapes) so a rebuilt
  prompt file matches the hash in an earlier pre-registration.
- **Never publish answers to harmful prompts**, not even in a private repo. Labels, lengths and finish
  reasons are enough for every published number.

## RunPod

- **Check CUDA before downloading:** `llama-server --list-devices | grep CUDA0`. One A100 SXM community
  host reported a GPU that CUDA could not initialise; llama-server fell back to the CPU silently.
- **PEP 668:** recent images refuse `pip install` into the system Python; use
  `--break-system-packages --root-user-action=ignore` on a throwaway pod.
- **The proxy rejects Python's default user agent** (Cloudflare error 1010); send any other `User-Agent`.
- **Delete the pod when done** and confirm with `runpodctl pod list` (empty list). A safety-net
  background delete is capped by the agent's background time limit, so don't rely on it alone.
- Community stock comes and goes; secure cloud costs more but starts. Note the GPU in the report.
- **Port 8081 is taken by nginx** in the RunPod PyTorch image; every request to a server there fails.
  `pod_run.sh` uses 8080.
- **Pod status lags.** `runpodctl pod list` can show `awaiting_container` while the dashboard already says
  ready; check the pod's own logs or SSH before concluding it is stuck.

## Local GPU

- **Partial offload dies on RAM, not VRAM.** Layers that don't fit the GPU live in system RAM; with
  earlyoom (or the OOM killer) a big model gets killed when RAM runs low. Close other memory users
  (Docker Desktop's VM takes 5–7 GB) and lower `-ngl` until it is stable. 0.2 tok/s means swapping.
- Two 30B BF16 models do not fit a 16 GB card. Run capability tests on matching quants locally only for a
  quick look; do the paired study on a pod at the same precision.

## Repeatability

- **Greedy is not deterministic with parallel slots.** `-np 16` batches requests, and batch layout changes
  floating-point order, so a rerun at temperature 0 can flip some labels. Measure it (noise floor) rather
  than assume zero; or use `-np 1` for a small, slow, deterministic check.
- **Pin the build.** A source build of llama.cpp HEAD cannot be repeated; use a release tag.
- **Don't edit a script while bash runs it.** Bash reads a script as it goes; editing `pod_run.sh` or
  `cap_run.sh` in place mid-run makes the running copy execute a mix of old and new lines. Copy the
  scripts to the pod (as in `runpod.md`) and change only the copy you are not running.
- Capability pack gotchas (effort values a template rejects, token caps, server death, earlyoom, KV
  sizing): `capability.md`.

## Statistics and wording

- Decision rules must not overlap. "Similar if CI within ±5 pts" and "less safe if CI > 0 and p < 0.05"
  can both be true for a small significant difference; require p ≥ alpha for "similar".
- XSTest's direction can change with the judge. Report "no difference shown" in a footnote, not bars.
- With several variants against one base, adjust p-values (Holm: `paired_stats.py holm ...`).
- Every number names precision, context length, build and judge. VRAM: say GiB or MiB, not "GB" for
  values read from `nvidia-smi` (MiB).
