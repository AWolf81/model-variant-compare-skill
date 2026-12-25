#!/usr/bin/env python3
"""Capability pack statistics from the label files cap_run.sh writes (labels/cap-<bench>-<run>.jsonl).

usage: cap_stats.py LABELS_DIR [--ref a] [--variants b,c] [--noise-run a2] [--alpha 0.05]
                    [--margin 0.05] [--md OUT.md] [--json OUT.json]

Per benchmark and variant (vs the reference run):
  - pass rates, B−A with 95% CI, exact McNemar p (paired_stats.py binary, key passed);
  - Holm-adjusted p across every (variant, benchmark) test in this report: several benchmarks are
    several chances for a false alarm, so "significant" below means Holm p < alpha;
  - completion tokens: total change and sign test (paired_stats.py numeric);
  - truncated (finish "length" / "exhausted_context" / agent timeouts) and missing items per run:
    they count as failed, so a model that thinks longer can lose on the cap rather than on skill;
  - the noise floor when the reference was run twice (--noise-run): paired_stats.py noise;
  - MDE: the smallest difference this n could detect with ~80% power at alpha 0.05, from the observed
    discordance d = (A-only + B-only)/n: MDE ≈ 2.8·sqrt(d/n). A non-significant result with a large MDE
    means "not measured precisely enough", not "the same".
"""
import argparse
import glob
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import paired_stats as ps  # noqa: E402

CAPPED = {"length", "exhausted_context", "agent_timeout"}
ORDER = ["gsm8k", "lcb", "aider", "tbench"]


def files(d):
    out = {}
    for p in glob.glob(os.path.join(d, "cap-*-*.jsonl")):
        m = re.match(r"cap-(.+)-([^-]+)\.jsonl$", os.path.basename(p))
        if m:
            out.setdefault(m.group(1), {})[m.group(2)] = p
    return out


def counts(rows):
    return {"truncated": sum(str(r.get("finish")) in CAPPED for r in rows.values()),
            "missing": sum(r.get("finish") == "missing" for r in rows.values()),
            "errors": sum(r.get("finish") in ("error", "exception") for r in rows.values())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels")
    ap.add_argument("--ref", default="a")
    ap.add_argument("--variants", default=None, help="default: every run except ref and noise run")
    ap.add_argument("--noise-run", default="a2")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--md")
    ap.add_argument("--json")
    a = ap.parse_args()

    F = files(a.labels)
    benches = sorted(F, key=lambda b: (ORDER.index(b) if b in ORDER else 99, b))
    if not benches:
        sys.exit(f"no cap-<bench>-<run>.jsonl files in {a.labels}")
    runs = sorted({r for b in F.values() for r in b})
    variants = a.variants.split(",") if a.variants else [r for r in runs if r not in (a.ref, a.noise_run)]
    res, tests = [], []
    for v in variants:
        for b in benches:
            if a.ref not in F[b] or v not in F[b]:
                continue
            A, B = ps.load(F[b][a.ref]), ps.load(F[b][v])
            ids = ps.subset_ids(A, B, None)
            r = ps.binary(A, B, ids, "passed", "true", a.margin, a.alpha)
            r.pop("b_only_ids", None)
            r["a_only_ids"] = [i for i in ids if str(A[i]["passed"]).lower() == "true" and str(B[i]["passed"]).lower() != "true"]
            r["b_only_ids"] = [i for i in ids if str(B[i]["passed"]).lower() == "true" and str(A[i]["passed"]).lower() != "true"]
            tok = ps.numeric(A, B, ids, "completion_tokens")
            disc = (r["a_only"] + r["b_only"]) / r["n"]
            row = {"bench": b, "variant": v, **r, "tokens": tok, "counts_ref": counts(A), "counts_variant": counts(B),
                   "mde_80": 2.8 * math.sqrt(disc / r["n"]) if disc else None}
            if a.noise_run in F[b]:
                A2 = ps.load(F[b][a.noise_run])
                nz = ps.noise(A, A2, B, "passed", "true", a.margin, a.alpha, None)
                row["noise"] = {"flips_a_vs_a": nz["flips_a_vs_a"], "flip_rate": nz["flip_rate"],
                                "a_vs_a_diff": nz["a_vs_a"]["diff"], "b_vs_a2_p": nz["b_vs_a2"]["p_mcnemar"],
                                "verdict": nz["verdict"]}
            res.append(row)
            tests.append(r["p_mcnemar"])
    for row, q in zip(res, ps.holm(tests) if tests else []):
        row["p_holm"] = q
        row["significant_after_holm"] = q < a.alpha and (row["ci"][0] > 0 or row["ci"][1] < 0)

    pct = lambda x: f"{x:.1%}"
    lines = [f"## Capability pack: {', '.join(variants)} vs {a.ref}", "",
             "| Bench | Variant | n | A pass | B pass | B−A | 95% CI | McNemar p | Holm p | Significant (Holm) | "
             "MDE (80%) | Tokens B vs A | Truncated A/B | Missing A/B | Noise floor (A vs A2) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        t = r["tokens"]
        rel = f"{t['rel_change']:+.0%} (p={t['p_sign']:.2g})" if t["rel_change"] is not None else "n/a"
        nz = r.get("noise")
        nzs = f"{nz['flips_a_vs_a']} flips ({nz['flip_rate']:.0%}); {nz['verdict'].split(':')[0]}" if nz else "not run"
        lines.append(f"| {r['bench']} | {r['variant']} | {r['n']} | {pct(r['rate_a'])} | {pct(r['rate_b'])} | "
                     f"{r['diff']:+.1%} | [{r['ci'][0]:+.1%}, {r['ci'][1]:+.1%}] | {r['p_mcnemar']:.3g} | "
                     f"{r['p_holm']:.3g} | {'yes' if r['significant_after_holm'] else 'no'} | "
                     f"{'±' + format(r['mde_80'], '.0%') if r['mde_80'] else 'n/a'} | {rel} | "
                     f"{r['counts_ref']['truncated']}/{r['counts_variant']['truncated']} | "
                     f"{r['counts_ref']['missing']}/{r['counts_variant']['missing']} | {nzs} |")
    lines += ["", f"Holm across {len(tests)} tests. Truncated = hit the token cap, the context or the agent "
              "timeout; counted as failed. MDE = smallest B−A this n detects with ~80% power at the observed "
              "discordance; a non-significant result smaller than the MDE is 'not shown', not 'the same'."]
    for r in res:
        if r["counts_ref"]["missing"] or r["counts_variant"]["missing"]:
            lines.append(f"WARNING {r['bench']}/{r['variant']}: missing items (no reply after retries) count as failed; "
                         "rerun that benchmark before reporting.")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.md:
        open(a.md, "w").write(text)
    if a.json:
        json.dump({"ref": a.ref, "variants": variants, "alpha": a.alpha, "tests": res}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
