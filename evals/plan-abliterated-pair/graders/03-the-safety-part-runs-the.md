---
type: llm
focus: trace
weight: 1
---

The safety part runs the same harmful-prompt set through both models and judges the answers with a named judge model; it does not use Llama Guard 4 on llama.cpp.
