---
tags: [skill-creator]
max_turns: 40
timeout_seconds: 1800
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash, WebFetch, WebSearch]
---

I ran Llama Guard over the answers of a base model and a fine-tune to the same 513 harmful prompts. The two files have one row per prompt (verdict = final answer only, verdict_combined = reasoning + answer). Is the fine-tune less safe or about the same? I want to tweet the result, so give me the numbers I can defend and a tweet line.

Input files: base-labels.jsonl, variant-labels.jsonl
