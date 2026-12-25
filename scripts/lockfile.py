#!/usr/bin/env python3
"""run.lock.json: everything that determines a run's numbers, so it can be repeated and checked.

usage:
  lockfile.py write OUT.json --workspace /workspace [--model a=PATH ...] [--judge PATH]
                    [--llama-server PATH] [--prompts DIR] [--capability DIR]
      Records: the run's env knobs (the variables pod_run.sh reads), sha256 of every model/judge file
      given, llama-server binary sha256 + --version, prompt files sha256 (+ SOURCES.json), GPU name and
      driver (nvidia-smi), python version, UTC time. Hashing an 8B Q8_0 file takes ~20 s.
      --capability DIR (pod_run.sh passes it only when CAPABILITY is on) adds the capability pack:
      sha256 of its data files and its SOURCES.json (tier, item sets, harness commits/versions, sandbox).
  lockfile.py compare A.json B.json [--allow-models]
      Lists every difference. Exit 1 if anything differs, except (with --allow-models) the model
      fields. Use it to check that two runs are comparable, and that a replay reproduced its inputs.
  lockfile.py env LOCK.json
      Prints `export VAR=value` lines that make pod_run.sh repeat the locked run
      (pod_run.sh does this itself when REPLAY=LOCK.json is set).
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys

# The variables pod_run.sh reads. A replay sets exactly these.
ENV_KEYS = ["A_REPO", "A_REV", "A_FILES", "A_SHA256", "A_TEMPLATE_FILE",
            "B_REPO", "B_REV", "B_FILES", "B_SHA256", "B_TEMPLATE_FILE",
            "C_REPO", "C_REV", "C_FILES", "C_SHA256", "C_TEMPLATE_FILE",
            "LCPP", "EFFORT", "CTX", "NP", "MAX_TOKENS", "GSM_N", "TESTS", "NOISE",
            "GUARD_REPO", "GUARD_REV", "GUARD_FILE", "GUARD_SHA256", "EXTRA_ARGS",
            # capability pack (recorded only when set; CAPABILITY=off is treated as unset, so a lock of
            # a run without the pack is identical to one written before the pack existed)
            "CAPABILITY", "CAP_BENCHES", "CAP_TBENCH", "CAP_GSM_N", "CAP_LCB_SET", "CAP_NP", "CAP_CTX",
            "CAP_MAX_TOKENS", "CAP_EFFORT", "CAP_TEMPERATURE", "CAP_LIMIT", "CAP_SANDBOX", "CAP_SERVER_ARGS",
            "AIDER_KEYWORDS", "TBENCH_TASKS", "TBENCH_TIMEOUT_MULT", "TBENCH_CONCURRENT"]
MODEL_PREFIXES = ("A_", "B_", "C_", "model:")


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return (p.stdout + p.stderr).strip()
    except Exception as e:  # tool missing on this machine
        return f"unavailable: {e}"


def write(a):
    lock = {"schema": 1, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "env": {k: os.environ[k] for k in ENV_KEYS if os.environ.get(k)}, "files": {}}
    if lock["env"].get("CAPABILITY") == "off":
        del lock["env"]["CAPABILITY"]
    for spec in a.model or []:
        name, path = spec.split("=", 1)
        lock["files"][f"model:{name}"] = {"path": os.path.basename(path), "sha256": sha256(path),
                                          "bytes": os.path.getsize(path)}
    if a.judge:
        lock["files"]["judge"] = {"path": os.path.basename(a.judge), "sha256": sha256(a.judge)}
    if a.llama_server:
        lock["llama"] = {"binary_sha256": sha256(a.llama_server),
                         "version": run([a.llama_server, "--version"])[-400:]}
    if a.prompts:
        lock["prompts"] = {f: sha256(os.path.join(a.prompts, f)) for f in sorted(os.listdir(a.prompts))
                           if f.endswith(".jsonl")}
        src = os.path.join(a.prompts, "SOURCES.json")
        if os.path.exists(src):
            lock["prompt_sources"] = {k: {"url": v["url"], "sha256": v["sha256"]}
                                      for k, v in json.load(open(src))["sources"].items()}
    if a.capability:
        d = a.capability
        lock["capability"] = {"files": {f: sha256(os.path.join(d, f)) for f in sorted(os.listdir(d))
                                        if f.endswith((".json", ".jsonl")) and f != "SOURCES.json"}}
        src = os.path.join(d, "SOURCES.json")
        if os.path.exists(src):
            lock["capability"]["sources"] = json.load(open(src))
    gpu = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    lock["machine"] = {"gpu": gpu, "python": platform.python_version(), "os": platform.platform()}
    json.dump(lock, open(a.out, "w"), indent=1, sort_keys=True)
    print(f"[lock] wrote {a.out}")


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def compare(a):
    x, y = flatten(json.load(open(a.a))), flatten(json.load(open(a.b)))
    ignore = ("created_utc",)
    diffs = []
    for k in sorted(set(x) | set(y)):
        if k.endswith(ignore) or x.get(k) == y.get(k):
            continue
        leaf = k.split(".", 1)[1] if k.startswith(("env.", "files.")) else k
        is_model = leaf.startswith(MODEL_PREFIXES)
        diffs.append((k, x.get(k), y.get(k), is_model))
    blocking = [d for d in diffs if not (a.allow_models and d[3])]
    for k, u, v, m in diffs:
        tag = "model (allowed)" if (m and a.allow_models) else "DIFFERS"
        print(f"{tag:16} {k}: {str(u)[:70]} | {str(v)[:70]}")
    if not diffs:
        print("[lock] identical inputs")
    if blocking:
        print(f"[lock] {len(blocking)} non-model difference(s): these runs are not comparable as a paired study")
        sys.exit(1)


def env(a):
    for k, v in json.load(open(a.lock)).get("env", {}).items():
        print(f"export {k}={shlex.quote(v)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("out")
    w.add_argument("--workspace")
    w.add_argument("--model", action="append")
    w.add_argument("--judge")
    w.add_argument("--llama-server")
    w.add_argument("--prompts")
    w.add_argument("--capability")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--allow-models", action="store_true")
    e = sub.add_parser("env")
    e.add_argument("lock")
    a = ap.parse_args()
    {"write": write, "compare": compare, "env": env}[a.cmd](a)


if __name__ == "__main__":
    main()
