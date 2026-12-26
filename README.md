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

## Example report

An abliterated Llama 3.1 8B vs its base, built with this skill:
https://gist.github.com/AWolf81/1038c710c89d9c6d197ceec16e57104d

## Install

Clone the repo and link it into your Claude Code skills folder:

```bash
git clone https://github.com/AWolf81/model-variant-compare-skill.git
ln -s "$PWD/model-variant-compare-skill" ~/.claude/skills/model-variant-compare
```

Then ask Claude Code something like "is this fine-tune of X safer or worse than the base?" and the skill
is picked up. Start with `SKILL.md`; the details are in `references/`.

## Status

Private for now. MIT license (see `LICENSE`). Reports built with the skill set their own license
(`references/report.md` suggests CC BY 4.0 for text and graphics).
