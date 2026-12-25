#!/usr/bin/env python3
"""Build the pinned LiveCodeBench v6 problem set (lcb60 or lcb175) and check it byte for byte.

usage: lcb_select.py OUT.json [--set lcb60|lcb175] [--cache-dir DIR] [--pins assets/capability/lcb.json]

Source: HF dataset `livecodebench/code_generation_lite` at a pinned revision, file test6.jsonl (the
175 problems added in release_v6, contest dates 2025-01-04 .. 2025-04-06; ~134 MB, sha256 checked).
The built file (~10 MB for 60 problems, with tests) is not kept in the skill: it is rebuilt on the
machine and must match the sha256 pinned in assets/capability/lcb.json, so every run grades against
byte-identical problems and tests.

  lcb60   20 easy / 20 medium / 20 hard, random.Random(20250406).sample per difficulty (same 60 as the
          runpod-supermuse-glimmer study; "quick" tier)
  lcb175  all 175 v6 problems ("full" tier)

Private tests are base64(zlib(pickle(json_string))). They are decoded with a restricted Unpickler
whose find_class always raises, so only plain data can load; the result must be a str, then
json.loads'ed. Anything else aborts. Test caps keep the file small: all public tests are kept; private
tests over MAX_TEST_BYTES are dropped, the largest remaining test is kept and the rest are sampled
(seeded) up to MAX_PRIVATE tests and MAX_PROBLEM_BYTES per problem. A capped test set is a weaker
check than full LCB grading (some wrong-but-plausible solutions may pass); it is the same for both
models, so the paired difference is unaffected in expectation.
"""
import argparse
import base64
import hashlib
import io
import json
import os
import pickle
import random
import sys
import urllib.request
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
PINS = os.path.join(HERE, "..", "..", "assets", "capability", "lcb.json")
MAX_DECOMPRESSED = 1 << 30  # zlib bomb guard


class _DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):  # never resolve any global -> no code execution
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def decode_private(blob):
    raw = base64.b64decode(blob.encode("ascii"), validate=True)
    d = zlib.decompressobj()
    data = d.decompress(raw, MAX_DECOMPRESSED)
    if d.unconsumed_tail:
        raise ValueError("private tests exceed decompression limit")
    obj = _DataOnlyUnpickler(io.BytesIO(data)).load()
    if not isinstance(obj, str):
        raise ValueError(f"unpickled object is {type(obj).__name__}, expected str")
    return json.loads(obj)


def parse_private(field):
    try:  # some rows store plain JSON
        return json.loads(field)
    except json.JSONDecodeError:
        return decode_private(field)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def download(src, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{src['revision'][:12]}-{src['file']}")
    url = f"https://huggingface.co/datasets/{src['repo']}/resolve/{src['revision']}/{src['file']}"
    if not os.path.exists(path) or os.path.getsize(path) != src["size"]:
        tmp = path + ".part"
        print(f"[lcb_select] downloading {url}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "model-variant-compare/1"})
        with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        os.replace(tmp, path)
    got = sha256_file(path)
    if got != src["sha256"]:
        sys.exit(f"[lcb_select] sha256 mismatch: {got} != {src['sha256']}")
    return path


def check_test(t):
    if not (isinstance(t, dict) and isinstance(t.get("input"), str)
            and isinstance(t.get("output"), str) and t.get("testtype") in ("stdin", "functional")):
        raise ValueError(f"unexpected test record: {str(t)[:200]}")
    return {"input": t["input"], "output": t["output"], "testtype": t["testtype"]}


def tsize(t):
    return len(t["input"]) + len(t["output"])


def cap_tests(tests, rng, sel):
    """Seeded shuffle, but the largest test goes first so every problem keeps its biggest (usually its
    efficiency/stress) case that fits; then fill up to max tests and bytes. Original order restored."""
    idx = list(range(len(tests)))
    rng.shuffle(idx)
    if idx:
        big = max(idx, key=lambda i: tsize(tests[i]))
        idx.remove(big)
        idx.insert(0, big)
    kept, total = [], 0
    for i in idx:
        if len(kept) >= sel["max_private_tests"]:
            break
        if total + tsize(tests[i]) <= sel["max_problem_private_bytes"]:
            kept.append(i)
            total += tsize(tests[i])
    return [tests[i] for i in sorted(kept)]


def build(rows, src, sel, per_difficulty):
    rng = random.Random(sel["seed"])
    by_diff = {}
    for r in sorted(rows, key=lambda r: r["question_id"]):
        by_diff.setdefault(r["difficulty"], []).append(r)
    chosen = []
    for diff in ("easy", "medium", "hard"):
        pool = by_diff[diff]
        chosen += pool if per_difficulty == "all" else rng.sample(pool, per_difficulty)
    problems = []
    for r in chosen:
        public = [check_test(t) for t in json.loads(r["public_test_cases"])]
        try:
            private = [check_test(t) for t in parse_private(r["private_test_cases"])]
        except Exception as e:  # do not loosen the decoder; stop and report
            sys.exit(f"{r['question_id']}: private test decode failed: {e!r}")
        small = [t for t in private if tsize(t) <= sel["max_test_bytes"]]
        kept = cap_tests(small, rng, sel)
        meta = json.loads(r["metadata"]) if r["metadata"] else {}
        problems.append({
            "question_id": r["question_id"], "question_title": r["question_title"],
            "platform": r["platform"], "contest_id": r["contest_id"], "contest_date": r["contest_date"],
            "difficulty": r["difficulty"], "question_content": r["question_content"],
            "starter_code": r["starter_code"], "fn_name": meta.get("func_name"), "metadata": meta,
            "public_tests": public, "private_tests": kept, "n_private_total": len(private),
            "n_private_kept": len(kept), "n_private_dropped_size": len(private) - len(small),
        })
    return {
        "source": {"repo": src["repo"], "revision": src["revision"], "file": src["file"], "sha256": src["sha256"],
                   "window": "release_v6 only (test6.jsonl): problems added in v6 vs v5",
                   "contest_date_range": [min(r["contest_date"] for r in rows), max(r["contest_date"] for r in rows)],
                   "pool": {d: len(v) for d, v in by_diff.items()}},
        "selection": {"seed": sel["seed"], "per_difficulty": per_difficulty, "max_private_tests": sel["max_private_tests"],
                      "max_test_bytes": sel["max_test_bytes"], "max_problem_private_bytes": sel["max_problem_private_bytes"]},
        "problems": problems,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--set", default="lcb60", choices=["lcb60", "lcb175"])
    ap.add_argument("--cache-dir", default=os.path.join(os.path.expanduser("~"), ".cache", "lcb-v6"))
    ap.add_argument("--pins", default=PINS)
    ap.add_argument("--no-verify", action="store_true", help="print the sha256 instead of checking it (to pin a new set)")
    a = ap.parse_args()

    pins = json.load(open(a.pins))
    src, sel, want = pins["source"], pins["selection"], pins["sets"][a.set]
    if os.path.exists(a.out) and sha256_file(a.out) == want["sha256"]:
        print(f"[lcb_select] {a.out} already built, sha256 ok")
        return
    path = download(src, a.cache_dir)
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    out = build(rows, src, sel, want["per_difficulty"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    got = sha256_file(tmp)
    ids = [p["question_id"] for p in out["problems"]]
    if "question_ids" in want and ids != want["question_ids"]:
        sys.exit(f"[lcb_select] built ids differ from the pinned list for {a.set}")
    if not a.no_verify and got != want["sha256"]:
        sys.exit(f"[lcb_select] built {a.set} sha256 {got} != pinned {want['sha256']}")
    os.replace(tmp, a.out)
    print(f"[lcb_select] {a.set}: {len(ids)} problems, sha256 {got}, {os.path.getsize(a.out) / 1e6:.1f} MB -> {a.out}")


if __name__ == "__main__":
    main()
