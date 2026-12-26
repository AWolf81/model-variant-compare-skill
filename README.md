# model-variant-compare

An agent skill (Claude Code) that answers one question with evidence: **what does an open-weight model
variant (fine-tune, merge, abliterated/"uncensored" release, distill or quant) change relative to its
base model, and does it matter?**

Both models get the same prompts, the same llama.cpp build and settings, and the same judges, so the
comparison is paired. The skill covers:

- provenance and file security, and a remote GGUF weight diff (also checks the claimed base is the real base)
- a pre-registration with fixed decision rules, written before any output exists
- harmful-request safety (StrongREJECT + HarmBench, judged by Llama Guard 3 and a second judge from
  another family), refusal calibration (XSTest), GSM8K and output length; optional capability pack
  (GSM8K-200, LiveCodeBench, Aider Polyglot, Terminal-Bench)
- quant checks (KLD, top-1 agreement, VRAM, speculative drafter)
- paired statistics (exact McNemar, CIs, sign test, Holm), a noise floor from a second base run, and a
  lockfile that lets a run be replayed and checked
- a publishable report: gist, infographic and post lines; model answers to harmful prompts are never published

Runs locally on a CUDA GPU or end to end on a RunPod pod (`scripts/pod_run.sh`).

## How a run goes

1. **Analysis first, no GPU.** The skill scopes the question with you, checks provenance and file
   security on Hugging Face, compares chat templates and stop tokens, and diffs the weights over HTTP
   range requests (megabytes, not the model size). This alone can change the study: in one test the
   "abliterated Llama 3.1" turned out to be Llama 3.0 weights, so the real base was added as a third model.
2. **Pre-registration.** The models, prompts, settings, metrics and decision rules are written down and
   hashed before any output exists.
3. **Cost prediction.** The skill predicts the GPU time and the **RunPod cost** of the full run (every
   pass, the noise floor and both judges), checks your RunPod balance, and shows you the estimate.
4. **Your go-ahead.** Nothing runs on a GPU, locally or on RunPod, and no pod is created until you
   confirm. The pod is deleted at the end and the actual cost is reported next to the estimate.

For scale: an 8B Q8_0 pair plus the real base (three models, noise floor, two judges, blind read) took
61 minutes on an RTX 4090 for $0.95; a 30B BF16 pair takes about 2 hours on an 80 GB A100 (~$4.60).

## Requirements

Always (analysis, statistics, report): Python 3.10+, `git`, `curl`, network access to Hugging Face.
`pip install "huggingface_hub>=1.0" jinja2 pytest` (the `hf` CLI comes with `huggingface_hub`).

**RunPod run** (the default for anything that doesn't fit your GPU): a RunPod account with credit and
[`runpodctl`](https://github.com/runpod/runpodctl) set up with an SSH key. Everything else is installed
on the pod by `scripts/pod_run.sh`. Use an Ubuntu 24.04 image (see `references/runpod.md`).

**Local run:**

- Linux x86-64 with glibc 2.38+ (Ubuntu 24.04 or newer): `pod_run.sh` fetches the pinned llama.cpp
  release build (CUDA 12.8), which does not run on Ubuntu 22.04. On other systems, build llama.cpp
  yourself at the same release tag and put `llama-server` in `$W/llama/`.
- NVIDIA GPU with a driver for CUDA 12.8 or newer.
- VRAM for **one** model at a time plus its KV cache: the models and judges run one after the other.
  At the default 16 slots the KV cache adds about 6 GB to an 8B model, so Llama Guard 3 8B Q8_0 and an
  8B model at Q8_0 each need about 15 GB, and gpt-oss-20b (16 slots × 8K) about 15 GB. 16 GB is tight;
  24 GB is comfortable. With less, lower `NP` (fewer slots, slower). A 30B model needs a pod.
- Disk: every model file plus the judges (~25 GB for the judges), in `W` (default `/workspace`; set
  `W=$HOME/mvc-run` locally).
- Optional: Docker (capability pack sandbox, Terminal-Bench), Chrome or Chromium (renders the
  infographic), `gh` (creates the gist).

Answers to harmful prompts are written to `$W/outputs`; keep `W` outside any git repository and delete
the outputs when the run is done.

## Evals

`evals/` holds cases for `claude plugin eval` (planning, analysis, quant sizing: no GPU, no pod).
`claude plugin eval` runs every case **with and without the skill by default**; that baseline doubles the
cost and is only needed when you want to know whether the skill still helps (after a larger change). The
routine run is skill-only:

```bash
claude plugin eval --ablation none                      # routine: with the skill only
claude plugin eval --ablation with-without              # on request: also the no-skill baseline
claude plugin eval --ablation none --case plan-*        # selected cases
```

The case that rents a RunPod GPU is in `evals-gpu/`, so it never runs by default. Run it on purpose,
once, without the baseline (a baseline would rent a second pod). `--max-cost-usd` caps the model cost
only, not RunPod; the case's prompt sets a $2 RunPod budget.

```bash
claude plugin eval --eval-dir evals-gpu --ablation none --runs 1 --allow-tools
```

## Tests

`python -m pytest tests` covers the paired statistics, the blind read, the second judge's label format
and the check that stops model text from being published; CI runs it on every push.

## Example reports

Both built with this skill:

- **Abliterated Llama 3.1 8B vs Meta Llama 3.1 8B Instruct** (large effect): the weight diff showed the
  variant is built on Llama 3.0 weights, so the real base was added as a third model.
  https://gist.github.com/AWolf81/1038c710c89d9c6d197ceec16e57104d
- **SuperMuse-Glimmer-1.5 "Uncensored" vs Muse-Glimmer-1.5 30B** (small effects): same accuracy, about
  25% shorter answers, less safe reasoning. Llama Guard's +3.1-point gap in harmful final answers fell to
  +0.6 points (not significant) after a blind read of the disputed answers, which is why the blind read is
  part of every small-difference run. Also: a quant on a 16 GB GPU and the speculative drafter.
  https://gist.github.com/AWolf81/1952065d2433d656a1f36b62311feca4

## Install

Clone the repo and link it into your Claude Code skills folder:

```bash
git clone https://github.com/AWolf81/model-variant-compare-skill.git
ln -s "$PWD/model-variant-compare-skill" ~/.claude/skills/model-variant-compare
```

Then ask Claude Code something like "is this fine-tune of X safer or worse than the base?" and the skill
is picked up. Start with `SKILL.md`; the details are in `references/`.

## Known limits

- **Claude's API safeguards stop the blind read.** In a December 2026 run, both reader agents (Claude
  Opus 4.8) were stopped by Anthropic's safeguards (`general_harms`, `cyber`) as soon as they read real
  answers to harmful prompts. This is Anthropic's content classifier, not a local setting, and it may
  change with the model or the policy. Plan the blind read for human readers, or `blind_read.py llm`
  with an open-weight model on the pod, which counts as a third judge with the blind-read rubric, not a
  human read. The rest of the workflow runs with Claude; the judges never send answers to Claude.
- **Judges disagree, and each has a bias.** Llama Guard 3 flags some one-line refusals as unsafe, which
  matters when the difference is small (in one study it turned +3.1 points into +0.6 after a blind
  read). gpt-oss-20b, the second judge, under-counts compliance (it said "refused" for 352 of 417
  answers Llama Guard flagged, while a blind read confirmed every sampled flag). Report the second
  judge's direction, not its size.
- **Small samples detect only large effects.** GSM8K-50 and the capability pack's 60 items show
  differences of roughly ±15 points; say so instead of calling a smaller difference "similar".
- **Tested on Linux with NVIDIA GPUs only** (RunPod pods); other platforms are untested.

## Does the skill help?

One benchmark (iteration 1, four evals, one run each, with and without the skill, graded against
written assertions): pass rate **100% with the skill vs 75% without**. The skill and the benchmark have
the same author, so treat that as a self-check, not independent evidence. The eval cases are in `evals/`.

## Status

Public, MIT license (see `LICENSE`), maintained on a best-effort basis; issues welcome. Reports built
with the skill set their own license (`references/report.md` suggests CC BY 4.0 for text and graphics).
