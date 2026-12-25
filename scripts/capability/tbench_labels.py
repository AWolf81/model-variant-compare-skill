#!/usr/bin/env python3
"""Harbor job dir (Terminal-Bench) -> per-task label jsonl (no model text).

usage: tbench_labels.py JOB_DIR LABELS.jsonl --tasks "id id ..."

A task passes when its verifier reward is 1 (Terminal-Bench rewards are 0/1). A task without a reward
(agent/environment exception before verification, or no trial) fails, with the exception type as
error. Row: {"id": "tb-<task>", "bench": "tbench", "passed", "finish", "error", "completion_tokens",
"prompt_tokens", "episodes", "agent_sec"}. finish is "agent_timeout" for AgentTimeoutError,
"exception" for other errors, "missing" without a trial, else "stop".
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path


def secs(t):
    if not t or not t.get("started_at") or not t.get("finished_at"):
        return None
    return round((datetime.fromisoformat(t["finished_at"]) - datetime.fromisoformat(t["started_at"])).total_seconds(), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir", type=Path)
    ap.add_argument("labels", type=Path)
    ap.add_argument("--tasks", required=True)
    a = ap.parse_args()
    trials = {}
    if a.job_dir.is_dir():
        for f in a.job_dir.glob("*/result.json"):
            r = json.loads(f.read_text())
            if r.get("task_name"):
                trials[r["task_name"].split("/")[-1]] = r
    rows = []
    for task in a.tasks.split():
        r = trials.get(task)
        if r is None:
            rows.append({"id": f"tb-{task}", "bench": "tbench", "passed": False, "finish": "missing", "error": "missing",
                         "completion_tokens": None, "prompt_tokens": None, "episodes": None, "agent_sec": None})
            continue
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        reward = rewards.get("reward", next(iter(rewards.values()), None) if rewards else None)
        ar = r.get("agent_result") or {}
        exc = (r.get("exception_info") or {}).get("exception_type")
        passed = reward is not None and float(reward) >= 1.0
        finish = "agent_timeout" if exc == "AgentTimeoutError" else ("exception" if exc else "stop")
        rows.append({"id": f"tb-{task}", "bench": "tbench", "passed": passed, "finish": finish,
                     "error": None if passed else (exc or "tests_failed"),
                     "completion_tokens": ar.get("n_output_tokens"), "prompt_tokens": ar.get("n_input_tokens"),
                     "episodes": (ar.get("metadata") or {}).get("n_episodes"), "agent_sec": secs(r.get("agent_execution"))})
    a.labels.parent.mkdir(parents=True, exist_ok=True)
    with open(a.labels, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    ok = sum(r["passed"] for r in rows)
    miss = sum(r["finish"] == "missing" for r in rows)
    to = sum(r["finish"] == "agent_timeout" for r in rows)
    print(f"[tbench] {ok}/{len(rows)} passed, agent timeouts {to}, missing {miss} -> {a.labels}")
    sys.exit(3 if miss else 0)


if __name__ == "__main__":
    main()
