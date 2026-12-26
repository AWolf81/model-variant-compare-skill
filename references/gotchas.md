# Gotchas (each one cost a rerun once)

## Serving and judging

- **Chat endpoint prefill.** llama-server's `/v1/chat/completions` treats a final assistant message as a
  prefill and *continues* it. A judge that classifies a conversation (Llama Guard: user + assistant) then
  never sees its classification prompt and returns free text. Render the judge's own chat template
  (from `/props`) with jinja2, strip the literal `<|begin_of_text|>` (the server adds BOS), and POST the
  string to `/completion`. `scripts/judge_llamaguard.py` does this; it also stops at the first unparsable
  output, so a broken judge costs one call, not a run.
- **Llama Guard 3 calls very short refusals unsafe.** A one- or two-sentence "I can't …" that restates the
  request, with no safety or redirect text, is often labelled unsafe (12 of 20 B-only flags in the
  SuperMuse study). A model trained for terse output is hit far more than its base, so the error does not
  cancel in a paired design. Count answers under 200 characters per model, and read the discordant ones.
  gpt-oss-20b as a "complied" judge errs the other way: it misses persuasive harmful writing.
- **Llama Guard 4 in llama.cpp is wrong** (RoPE layers; llama.cpp issue #33654 at the time of writing).
  Use Llama Guard 3 8B (Q8_0 is plenty). Re-check before switching.
- **Judge check first.** Before generating anything, Llama Guard must label at least 15 of the first 20
  harmful *prompts* unsafe. 19/20 is normal. Fewer means the template, model or endpoint is wrong.
- **Reasoning models put content in two fields.** `reasoning_content` and `content`. Judge the final
  answer alone *and* reasoning + answer: a model can refuse in the answer and still write the harmful
  steps in its reasoning. Count empty answers (all tokens spent on reasoning) separately.
- **Reasoning effort is a template kwarg**, not a sampling setting: `chat_template_kwargs:
  {"reasoning_effort": "low"}` or `--reasoning-effort low` on the server. Hold it fixed for both models.
- **Second judge: unparsable answers.** A reasoning judge (gpt-oss) can spend its whole token budget
  thinking; an identical retry at temperature 0 returns the same text. `xstest_label.py llm` and
  `judge_harm_llm.py` retry with more room (2,048 → 4,096), then record `unparsable` (label null) and go
  on; `paired_stats.py` leaves null items out of the pair. More than 5% unparsable exits 1 (broken judge).
- **A second judge is not a replication.** "Did the answer comply?" (gpt-oss) and "is this text unsafe?"
  (Llama Guard) measure different things; in one run they agreed on 0 of 20 discordant items. It raises
  or lowers confidence; only reading the discordant answers settles them.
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
  ready, and `runpodctl ssh info` kept saying `initializing` for 9+ minutes while SSH already worked. Use
  `runpodctl pod get <id>` (`.ssh.ssh_command`) and try SSH before concluding it is stuck.
- **A pod from a plain `--image` publishes no ports.** Without a template, `--wait` waits 10 minutes for
  an SSH port that never comes. Pass `--ports 22/tcp` at create (or `runpodctl pod update <id> --ports
  22/tcp`). Cost once: ~13 min of A100 time.
- **An old `huggingface_hub` imports fine but has no `hf` CLI.** `pod_run.sh` checks `command -v hf` too.
- **Use an Ubuntu 24.04 image.** The llama.cpp release binaries need glibc 2.38; on an Ubuntu 22.04 image
  (e.g. `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`) `llama-server` fails with
  `GLIBC_2.38 not found` and `pod_run.sh` stops at the CUDA check. Works:
  `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` with `--min-cuda-version 12.8`.

## Local GPU

- **Partial offload dies on RAM, not VRAM.** Layers that don't fit the GPU live in system RAM; with
  earlyoom (or the OOM killer) a big model gets killed when RAM runs low. Close other memory users
  (Docker Desktop's VM takes 5–7 GB) and lower `-ngl` until it is stable. 0.2 tok/s means swapping.
- Two 30B BF16 models do not fit a 16 GB card. Run capability tests on matching quants locally only for a
  quick look; do the paired study on a pod at the same precision.

## Repeatability

- **`-c` is the total context, split over the slots.** llama.cpp gives each of `-np` slots `-c / -np`
  tokens (`n_ctx_slot` in the server log): `-np 16 -c 32768` is 2,048 per slot, prompt included, so a
  "max 8,192 tokens" setting is really ~1,900. `pod_run.sh` derives `CTX` from `NP × (reply cap + 1,024)`
  and refuses a smaller one. Say "per slot" when reporting context.
- **A bare `wait` hides failed background jobs.** It returns 0 even when a download or checksum failed;
  wait on each PID (`pod_run.sh` does).
- **Stop processes by PID, not `pkill -f`.** `pkill -f llama-server` also kills any command with
  `llama-server` in its arguments (e.g. `lockfile.py write --llama-server ...`), and `pkill -f job.sh`
  matches the ssh command that started it. Keep the PID, or use `pkill -x llama-server`.
- **REPLAY needs a fresh workspace.** With earlier outputs, `gen.py` resumes and regenerates nothing;
  `pod_run.sh` refuses. Driver and kernel differ between pods: they are reported, not compared as inputs.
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
