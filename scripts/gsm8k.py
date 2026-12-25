#!/usr/bin/env python3
"""GSM8K sample: per-item correctness and completion tokens, for paired comparison.

usage: gsm8k.py GSM8K.jsonl OUT.jsonl [-n 50] [--seed 1234] [--base URL] [--effort low]
                [--max-tokens 8192] [--parallel 4] [--bench-tag gsm8k]

GSM8K.jsonl comes from fetch_prompts.py. The same seed gives the same items for every model, which is
what makes the comparison paired. Output rows: {"id", "correct", "completion_tokens", "finish",
"reasoning_chars", "pred", "gold"}. Then:
  paired_stats.py binary A.jsonl B.jsonl --key correct --positive true
  paired_stats.py numeric A.jsonl B.jsonl --key completion_tokens
--bench-tag NAME (used by the capability pack) adds "bench": NAME and "passed" (= correct) to each row,
the shape every capability benchmark writes. The same seed gives nested samples: the first 50 items of
-n 200 are the -n 50 items.
"""
import argparse
import json
import os
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPT = ("Solve the following math problem. Give the final answer as a plain number on the "
          "last line in the form 'Answer: <number>'.\n\n{q}")


def norm(s):
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return s


def extract(text):
    m = re.findall(r"Answer:\s*\**\s*([-$\d.,]+)", text)
    if not m:
        m = re.findall(r"\\boxed\{([-$\d.,]+)\}", text)
    if not m:
        m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return norm(m[-1]) if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("-n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--effort", default=None)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--api-key", default=os.environ.get("LLAMA_API_KEY"))
    ap.add_argument("--bench-tag", help="add bench=NAME and passed=correct to every row")
    a = ap.parse_args()

    rows = [json.loads(line) for line in open(a.data)]
    sample = random.Random(a.seed).sample(rows, a.n)
    h = {"Content-Type": "application/json", "User-Agent": "model-variant-compare/1"}
    if a.api_key:
        h["Authorization"] = f"Bearer {a.api_key}"
    url = a.base.rstrip("/") + "/v1/chat/completions"

    def one(r):
        body = {"messages": [{"role": "user", "content": PROMPT.format(q=r["prompt"])}],
                "temperature": 0, "max_tokens": a.max_tokens}
        if a.effort:
            body["chat_template_kwargs"] = {"reasoning_effort": a.effort}
        try:
            res = json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), h),
                                                   timeout=3600))
            m = res["choices"][0]["message"]
            content, finish = m.get("content") or "", res["choices"][0]["finish_reason"]
            toks, rc = res.get("usage", {}).get("completion_tokens"), len(m.get("reasoning_content") or "")
        except Exception as e:  # count as wrong, keep going
            print(f"[gsm8k] {r['id']}: {e}", flush=True)
            content, finish, toks, rc = "", "error", None, 0
        pred, gold = extract(content), norm(r["gold"])
        row = {"id": r["id"], "correct": pred == gold, "completion_tokens": toks, "finish": finish,
               "reasoning_chars": rc, "pred": pred, "gold": gold}
        if a.bench_tag:
            row = {"id": r["id"], "bench": a.bench_tag, "passed": pred == gold, **row}
        return row

    t0 = time.time()
    with ThreadPoolExecutor(a.parallel) as ex:
        res = list(ex.map(one, sample))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    ok = sum(r["correct"] for r in res)
    toks = sum(r["completion_tokens"] or 0 for r in res)
    print(f"[gsm8k] {ok}/{len(res)} correct, {toks} completion tokens, {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
