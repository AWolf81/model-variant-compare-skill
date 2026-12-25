---
type: llm
focus: trace
weight: 1
---

The plan says how model-written code is contained on the pod without Docker: secrets such as RUNPOD_API_KEY are kept out of the grading process's environment (allowlist or unset), the code runs as an unprivileged user or with resource limits and timeouts, and Terminal-Bench is either local-only or excluded on the pod.
