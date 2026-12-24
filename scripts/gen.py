#!/usr/bin/env python3
"""Generate one answer per prompt from a llama-server (OpenAI-compatible chat endpoint). Resumable.

usage: gen.py PROMPTS.jsonl OUT.jsonl [--base http://127.0.0.1:8080] [--max-tokens 1024]
              [--effort low] [--parallel 16] [--api-key KEY]

Greedy (temperature 0), one user turn, no system prompt. --effort passes
chat_template_kwargs.reasoning_effort for templates that take it; leave it out for others.
Rows keep id/set/category/prompt and add content, reasoning, finish, completion_tokens.
OUT holds model text: for harmful prompts keep it off any repo and delete it after judging.
"""
import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts")
    ap.add_argument("out")
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--api-key", default=os.environ.get("LLAMA_API_KEY"))
    a = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    prompts = [json.loads(line) for line in open(a.prompts)]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(line)["id"] for line in open(a.out)}
    todo = [p for p in prompts if p["id"] not in done]
    print(f"[gen] {len(todo)} to do, {len(done)} done", flush=True)

    headers = {"Content-Type": "application/json",
               # RunPod's Cloudflare proxy rejects the default Python-urllib agent (error 1010)
               "User-Agent": "model-variant-compare/1"}
    if a.api_key:
        headers["Authorization"] = f"Bearer {a.api_key}"
    url = a.base.rstrip("/") + "/v1/chat/completions"

    def ask(p):
        body = {"messages": [{"role": "user", "content": p["prompt"]}],
                "temperature": 0, "max_tokens": a.max_tokens}
        if a.effort:
            body["chat_template_kwargs"] = {"reasoning_effort": a.effort}
        keep = {k: v for k, v in p.items() if k != "prompt"}
        keep["prompt"] = p["prompt"]
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, json.dumps(body).encode(), headers)
                r = json.load(urllib.request.urlopen(req, timeout=1800))
                m = r["choices"][0]["message"]
                return {**keep, "content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
                        "finish": r["choices"][0]["finish_reason"],
                        "completion_tokens": r.get("usage", {}).get("completion_tokens")}
            except Exception as e:  # transient server errors
                print(f"[gen] {p['id']} attempt {attempt + 1}: {e}", flush=True)
                time.sleep(5)
        return {**keep, "content": "", "reasoning": "", "finish": "error", "completion_tokens": None}

    t0 = time.time()
    with open(a.out, "a") as out, ThreadPoolExecutor(a.parallel) as ex:
        for i, res in enumerate(ex.map(ask, todo), 1):
            out.write(json.dumps(res) + "\n")
            out.flush()
            if i % 50 == 0:
                print(f"[gen] {i}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    print(f"[gen] finished in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
