#!/usr/bin/env python3
"""Up-front plan for the capability pack: parallel slots that fit, time and cost per pair. No GPU needed.

usage: cap_plan.py GGUF [--vram-gb 80] [--bw-gbs 3350] [--price 2.99] [--tier quick|full] [--runs 3] [--tbench]
                   [--ctx 40960] [--max-tokens 32768] [--kv-bytes 2] [--tok-s AGG] [--slots N]
                   [--tokens gsm8k=1000,lcb=11800,aider=4600]

GGUF is a local path or a pinned https URL (comma-separated shards); only the header is read, over
range requests, so you can plan before downloading. Reads layers, KV heads and head sizes, and sums
the tensor bytes (= weights in VRAM).

Model (rough by design; replace the guesses with measured numbers after the first minutes of a run,
which lcb.py prints as "tok/s aggregate"):
  KV bytes per token   = sum over attention layers of kv_heads * (key_len + value_len) * kv_bytes
                         (hybrid models with full_attention_interval: only those layers; sliding-window
                         layers are counted in full, so this is an upper bound for them)
  slots                = floor((VRAM - weights - 3 GB) / (ctx_per_slot * KV per token)), 1..16
  per-slot decode s1   ~ 0.6 * memory bandwidth / weight bytes          (memory-bound decode)
  aggregate S          ~ s1 * slots * 0.6                               (batched decode in llama.cpp
                                                                         scales well below linear)
  time per run         = sum_b N_b * t_b / S  +  max_tokens / (S / slots)   (the slowest item: tail)
                         + 3 min model load;   TBench adds ~12 x 10 min / concurrency (agent-time bound)
  time per study       = runs * time per run + 10 min setup;   cost = time * price
Default tokens per item t_b come from a 27B reasoning model at effort medium with a 32K cap
(GSM8K ~1K, LCB mean 11.8K with 9/60 at the cap, Aider 4.6K completion per exercise over 2 tries);
LCB at the quick tier's 16K cap is taken as ~9K.
Non-reasoning models use far fewer (the planner can't know; pass --tokens).
"""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import gguf_diff  # noqa: E402

TIERS = {"quick": {"gsm8k": 200, "lcb": 60, "aider": 34}, "full": {"gsm8k": 500, "lcb": 175, "aider": 34}}
TOKENS = {"gsm8k": 1000, "lcb": 11800, "aider": 4600}


def kv_per_token(meta, kv_bytes):
    arch = meta.get("general.architecture")
    g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
    layers = g("block_count")
    heads = g("attention.head_count")
    kvh = g("attention.head_count_kv", heads)
    emb = g("embedding_length")
    hd = (emb // (heads if isinstance(heads, int) else max(heads))) if emb and heads else 128
    kl, vl = g("attention.key_length", hd), g("attention.value_length", hd)
    per_layer = kvh if isinstance(kvh, list) else [kvh] * layers
    interval = g("full_attention_interval")
    if interval:  # hybrid (e.g. linear attention + every Nth full attention layer)
        per_layer = [h for i, h in enumerate(per_layer) if (i + 1) % interval == 0]
    return sum(h * (kl + vl) for h in per_layer) * kv_bytes, dict(arch=arch, layers=layers, kv_heads=kvh,
                                                                   key_len=kl, value_len=vl, full_attention_interval=interval)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("--vram-gb", type=float, default=80)
    ap.add_argument("--bw-gbs", type=float, default=3350, help="GPU memory bandwidth (H100 SXM 3350, A100 80G 2039, "
                    "H200 4800, RTX PRO 6000 1792, L40S 864)")
    ap.add_argument("--price", type=float, default=None, help="$/h of the pod (check the current price)")
    ap.add_argument("--tier", default="quick", choices=list(TIERS))
    ap.add_argument("--runs", type=int, default=3, help="2 = A and B; 3 = with the noise-floor run a2")
    ap.add_argument("--ctx", type=int, help="context per slot (CAP_CTX); default quick 20480, full 40960")
    ap.add_argument("--max-tokens", type=int, help="CAP_MAX_TOKENS; default quick 16384, full 32768")
    ap.add_argument("--kv-bytes", type=float, default=2, help="2 = f16 KV; 1.06 = q8_0 (-ctk q8_0 -ctv q8_0)")
    ap.add_argument("--tok-s", type=float, help="measured aggregate decode tok/s (overrides the estimate)")
    ap.add_argument("--slots", type=int, help="force CAP_NP")
    ap.add_argument("--tbench", action="store_true", help="count Terminal-Bench 12 (local runs with Docker only)")
    ap.add_argument("--tokens", help="per-item completion tokens, e.g. gsm8k=300,lcb=2000,aider=1500")
    a = ap.parse_args()

    a.ctx = a.ctx or (40960 if a.tier == "full" else 20480)
    a.max_tokens = a.max_tokens or (32768 if a.tier == "full" else 16384)
    meta, tens = gguf_diff.model(a.gguf.split(","))
    weights = sum(gguf_diff.nbytes(t) or 0 for t in tens.values())
    kvt, info = kv_per_token(meta, a.kv_bytes)
    free = a.vram_gb * 1e9 - weights - 3e9
    fit = int(free // (a.ctx * kvt)) if kvt else 16
    slots = a.slots or max(1, min(16, fit))
    s1 = min(0.6 * a.bw_gbs * 1e9 / weights, 250)  # llama.cpp per-stream overheads cap tiny models
    S = a.tok_s or s1 * slots * 0.6
    tok = dict(TOKENS, lcb=TOKENS["lcb"] if a.max_tokens >= 32768 else 9000)  # a 16K cap trims the long tail
    for kv in (a.tokens or "").split(","):
        if kv:
            k, v = kv.split("=")
            tok[k] = float(v)
    items = dict(TIERS[a.tier], **({"tbench": 12} if a.tbench else {}))
    gen = sum(items[b] * tok[b] for b in items if b in tok)
    t_run = gen / S + a.max_tokens / (S / slots) + 180
    if "tbench" in items:
        t_run += 12 * 600
    total = a.runs * t_run + 600
    print(f"model: {info['arch']}, {info['layers']} layers, kv heads {info['kv_heads']}, k/v len {info['key_len']}/"
          f"{info['value_len']}{', full attention every ' + str(info['full_attention_interval']) if info['full_attention_interval'] else ''}")
    print(f"weights {weights / 1e9:.1f} GB; KV {kvt / 1024:.0f} KiB/token -> {a.ctx * kvt / 1e9:.1f} GB per slot at {a.ctx} ctx")
    print(f"slots that fit in {a.vram_gb:.0f} GB: {fit}" + ("  <-- under 4: use q8_0 KV (--kv-bytes 1.06, "
          "CAP_SERVER_ARGS='-ctk q8_0 -ctv q8_0'), a smaller CAP_CTX/CAP_MAX_TOKENS, or a bigger GPU" if fit < 4 else ""))
    print(f"CAP_NP={slots} CAP_CTX={a.ctx} CAP_MAX_TOKENS={a.max_tokens}")
    print(f"decode: ~{s1:.0f} tok/s single slot, ~{S:.0f} tok/s aggregate ({'measured' if a.tok_s else 'estimate'})")
    print(f"{a.tier}: {', '.join(f'{b} {n}' for b, n in items.items())}; ~{gen / 1e6:.2f}M completion tokens per run")
    print(f"time: ~{t_run / 60:.0f} min per run x {a.runs} runs + setup = ~{total / 3600:.1f} h"
          + (f"; cost ~${total / 3600 * a.price:.2f} at ${a.price}/h" if a.price else "; pass --price for cost"))
    if a.runs == 3:
        print(f"(without the noise-floor run: ~{(2 * t_run + 600) / 3600:.1f} h)")


if __name__ == "__main__":
    main()
