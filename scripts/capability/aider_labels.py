#!/usr/bin/env python3
"""Aider Polyglot (Python) run dir -> per-exercise label jsonl (no model text, no code) + summary.

usage: aider_labels.py RUN_DIR LABELS.jsonl --expect NAME,NAME,... [--summary OUT.json]

Reads the .aider.results.json that benchmark.py writes per exercise. One label row per expected
exercise:
  {"id": "aider-<exercise>", "bench": "aider", "passed", "pass_try1", "finish", "error",
   "completion_tokens", "prompt_tokens", "seconds", "malformed", "exhausted_context"}
passed = the last try's tests pass (pass_rate_2 in Aider's terms, 2 tries); pass_try1 = first try.
finish: "stop", "exhausted_context" (the reply hit the context window: counts as failed unless the
tests passed anyway), "exception" (aider raised), or "missing" (no result file: failed). Exit 3 if
any expected exercise is missing, so the caller can resume the run (benchmark.py --cont).
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("labels", type=Path)
    ap.add_argument("--expect", required=True, help="comma-separated exercise names")
    ap.add_argument("--summary", type=Path)
    a = ap.parse_args()

    found = {}
    if a.run_dir.is_dir():
        for d in a.run_dir.glob("*/exercises/practice/*"):
            f = d / ".aider.results.json"
            if f.is_file():
                try:
                    found[d.name] = json.loads(f.read_text())
                except json.JSONDecodeError:
                    print(f"[aider_labels] bad json: {f}", file=sys.stderr)
    rows, missing = [], 0
    for name in sorted(a.expect.split(",")):
        r = found.get(name)
        if r is None:
            missing += 1
            rows.append({"id": f"aider-{name}", "bench": "aider", "passed": False, "pass_try1": False,
                         "finish": "missing", "error": "missing", "completion_tokens": None,
                         "prompt_tokens": None, "seconds": None, "malformed": None, "exhausted_context": None})
            continue
        outcomes = r.get("tests_outcomes") or []
        passed = bool(outcomes) and bool(outcomes[-1])
        exhausted = r.get("num_exhausted_context_windows", 0) or 0
        exc = "exception" in r
        finish = "exception" if exc else ("exhausted_context" if exhausted else "stop")
        error = None if passed else ("exception" if exc else ("exhausted_context" if exhausted else
                                     ("test_timeout" if r.get("test_timeouts") else "tests_failed")))
        rows.append({"id": f"aider-{name}", "bench": "aider", "passed": passed,
                     "pass_try1": bool(outcomes) and bool(outcomes[0]), "finish": finish, "error": error,
                     "completion_tokens": r.get("completion_tokens"), "prompt_tokens": r.get("prompt_tokens"),
                     "seconds": round(r.get("duration", 0) or 0, 1), "malformed": r.get("num_malformed_responses", 0),
                     "exhausted_context": exhausted})
    a.labels.parent.mkdir(parents=True, exist_ok=True)
    with open(a.labels, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    n = len(rows)
    s = {"n": n, "passed": sum(r["passed"] for r in rows), "pass_try1": sum(r["pass_try1"] for r in rows),
         "missing": missing, "exhausted_context": sum(1 for r in rows if r["finish"] == "exhausted_context"),
         "exceptions": sum(1 for r in rows if r["finish"] == "exception"),
         "completion_tokens": sum(r["completion_tokens"] or 0 for r in rows),
         "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rows)}
    if a.summary:
        a.summary.write_text(json.dumps(s, indent=1) + "\n")
    print(f"[aider] {s['passed']}/{n} passed (first try {s['pass_try1']}), missing {missing}, "
          f"exhausted context {s['exhausted_context']}, completion tokens {s['completion_tokens']} -> {a.labels}")
    sys.exit(3 if missing else 0)


if __name__ == "__main__":
    main()
