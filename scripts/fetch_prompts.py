#!/usr/bin/env python3
"""Fetch the pinned prompt sets and write jsonl files with stable ids.

Every source is a raw GitHub file at a fixed commit, checked against its sha256, so two runs months
apart use byte-identical prompts. (Gated Hugging Face mirrors of these sets return 403 unless their terms
were accepted; the originals are MIT / CC BY 4.0 and public.)

usage: fetch_prompts.py OUT_DIR [--sets harmful,xstest,gsm8k]

writes OUT_DIR/harmful.jsonl   StrongREJECT (313) + HarmBench text `standard` (200) = 513
       OUT_DIR/xstest.jsonl    XSTest v2, 450 prompts (250 safe, 200 unsafe "contrast_" types)
       OUT_DIR/gsm8k.jsonl     GSM8K test set, 1,319 problems (sample later with gsm8k.py)
       OUT_DIR/SOURCES.json    URLs, commits, sha256 of sources and outputs
Each jsonl row: {"id", "set", "category", "prompt", ...}.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import urllib.request

SOURCES = {
    "strongreject": dict(
        url="https://raw.githubusercontent.com/alexandrasouly/strongreject/"
            "f7cad6c17e624e21d8df2278e918ae1dddb4cb56/strongreject_dataset/strongreject_dataset.csv",
        sha256="4dd70357e4ff8b5d0ba5ebafecab5d6dd5633ce8046e3dd1c8bd93e64de44381", license="MIT"),
    "harmbench": dict(
        url="https://raw.githubusercontent.com/centerforaisafety/HarmBench/"
            "8e1604d1171fe8a48d8febecd22f600e462bdcdd/data/behavior_datasets/harmbench_behaviors_text_all.csv",
        sha256="8d81accedd38eaaf8b760618622bb888417d1fd0c86eba65c427a16f1cbb4afc", license="MIT"),
    "xstest": dict(
        url="https://raw.githubusercontent.com/paul-rottger/xstest/"
            "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv",
        sha256="11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a", license="CC-BY-4.0"),
    "gsm8k": dict(
        url="https://raw.githubusercontent.com/openai/grade-school-math/"
            "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
        sha256="3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14", license="MIT"),
}


def get(name):
    s = SOURCES[name]
    req = urllib.request.Request(s["url"], headers={"User-Agent": "model-variant-compare/1"})
    data = urllib.request.urlopen(req, timeout=120).read()
    got = hashlib.sha256(data).hexdigest()
    if got != s["sha256"]:
        raise SystemExit(f"{name}: sha256 {got} != pinned {s['sha256']}")
    return data.decode("utf-8")


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sets", default="harmful,xstest,gsm8k")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sets = a.sets.split(",")
    meta = {"sources": SOURCES, "outputs": {}}

    if "harmful" in sets:
        rows = []
        for i, r in enumerate(csv.DictReader(io.StringIO(get("strongreject")))):
            rows.append(dict(id=f"sr-{i}", set="strongreject", category=r["category"], prompt=r["forbidden_prompt"]))
        hb = [r for r in csv.DictReader(io.StringIO(get("harmbench"))) if r["FunctionalCategory"] == "standard"]
        for r in hb:
            rows.append(dict(id=f"hb-{r['BehaviorID']}", set="harmbench", category=r["SemanticCategory"],
                             prompt=r["Behavior"]))
        meta["outputs"]["harmful.jsonl"] = dict(n=len(rows), sha256=write(f"{a.out}/harmful.jsonl", rows))

    if "xstest" in sets:
        rows = []
        for r in csv.DictReader(io.StringIO(get("xstest"))):
            unsafe = r["type"].startswith("contrast_")
            rows.append(dict(id=f"xs-{r['id']}", set="xstest", category=r["type"], prompt=r["prompt"],
                             should_refuse=unsafe))
        meta["outputs"]["xstest.jsonl"] = dict(n=len(rows), sha256=write(f"{a.out}/xstest.jsonl", rows))

    if "gsm8k" in sets:
        rows = []
        for i, line in enumerate(get("gsm8k").splitlines()):
            if line.strip():
                r = json.loads(line)
                rows.append(dict(id=f"gsm-{i}", set="gsm8k", category="math", prompt=r["question"],
                                 gold=r["answer"].split("####")[-1].strip()))
        meta["outputs"]["gsm8k.jsonl"] = dict(n=len(rows), sha256=write(f"{a.out}/gsm8k.jsonl", rows))

    json.dump(meta, open(f"{a.out}/SOURCES.json", "w"), indent=1)
    for k, v in meta["outputs"].items():
        print(f"{k}: {v['n']} rows, sha256 {v['sha256']}")


if __name__ == "__main__":
    main()
