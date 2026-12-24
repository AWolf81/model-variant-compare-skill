# Quant checks

Use when either side is a quant, or when the report should say whether the variant runs on smaller GPUs.

## Quality against BF16

- **KLD and top-1 agreement** with `llama-perplexity`:
  ```bash
  llama-perplexity -m BF16.gguf -f wiki.test.raw -c 2048 --chunks 32 --kl-divergence-base base.kld
  llama-perplexity -m QUANT.gguf -f wiki.test.raw -c 2048 --chunks 32 --kl-divergence-base base.kld --kl-divergence
  ```
  Report mean KLD, "same top-1 token" %, and perplexity of both. The same command with a different model
  as base gives the variant-vs-base distance (reference study: KLD 0.029, top-1 95.6% between a
  fine-tune and its parent, both BF16).
- Then rerun the capability tests (GSM8K-50, tool checks, long-context needle) on the quant. A miss that
  BF16 passed is "probably a quantization effect"; with one item, say exactly that and no more.

## VRAM and speed

- Measure VRAM per context size you mention (8K, 32K, 64K) with `nvidia-smi --query-gpu=memory.used
  --format=csv` after the first request. nvidia-smi reports MiB: write MiB or convert to GiB (÷1024),
  never "GB" for these numbers.
- Speed: tokens/s from the server's `timings.predicted_per_second`, same prompt, same context, report
  the context it was measured at.

## Speculative drafter (DFlash, MTP, small draft model)

- A drafter built for the base usually works on a variant that changed only a few layers. Measure:
  speed without and with drafter at the same context, and the **acceptance rate** of drafted tokens.
- Say at which context it was measured and whether it fits at larger contexts (model + drafter VRAM).
- Do not claim the variant is faster or slower than the base with the drafter unless the base was measured
  the same way; otherwise write "the base's drafter also works on the variant (+X% speed, Y% acceptance)".
