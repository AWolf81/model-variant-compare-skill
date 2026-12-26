# Report layout

The reference report is a secret GitHub gist (link-shareable, timestamped history). Build it with
`scripts/make_gist.py`; don't assemble files by hand. Examples:
https://gist.github.com/AWolf81/1038c710c89d9c6d197ceec16e57104d (large effect, three models) and
https://gist.github.com/AWolf81/1952065d2433d656a1f36b62311feca4 (small effects, a blind-read correction as an update, a 16 GB section).

## Files (fixed names from make_gist.py)

| File | Content |
|---|---|
| `01-<Variant>-vs-<Base>.md` | the write-up (below); its `## Appendix` table is generated |
| `02-infographic.png` | 1600×900 rendered at 2× (3200×1800) |
| `Appendix01-preregistration.md` | hashed or committed before the run |
| `Appendix02-summary.json` | output of the analysis |
| `Appendix03-paired-stats.md` | paired_stats output, plus noise.txt |
| `Appendix04-weight-diff.json` | all gguf_diff results, keyed by name |
| `Appendix05-labels.jsonl` | every label file merged, `source` field per row; no text (checked) |
| `Appendix06-run.lock.json` | the run lockfile |
| `Appendix07-scripts.md` | scripts as run, one fenced block each |
| `Appendix08-infographic.html` | infographic source |

```bash
python3 scripts/make_gist.py --out gist/ --writeup 01-X-vs-Y.md --prereg prereg.md \
  --summary summary.json --stats stats.md --noise labels/noise.txt \
  --weight-diff vs-base=diff.json --labels labels/ --lock labels/run.lock.json \
  --scripts scripts/*.py scripts/pod_run.sh --infographic-html infographic.html
gh gist create gist/01-*.md            # secret; prints the URL (only after the user says go)
git clone https://gist.github.com/<id>.git clone/
python3 scripts/make_gist.py --replace --gist-url <url> --out clone/ <same inputs>
git -C clone add -A && git -C clone commit -m report && git -C clone push
```

In the write-up, embed the image as `![Infographic](<gist raw>/02-infographic.png)` and end the post
lines with `<gist link>`; `--gist-url` fills both. The CDN caches raw files for a few minutes after a
push; verify with a commit-pinned raw URL (`…/raw/<full sha>/02-infographic.png`).

## Write-up sections

1. Title stating the result ("same accuracy, shorter answers, slightly weaker safety").
2. One paragraph: what the variant is, what was compared, when.
3. Infographic.
4. **Summary table** with columns Base | Variant | **Difference real?** (test and p, or "Same", or "No").
5. One section per test: what was run, numbers, and what it does and doesn't show. Limits paragraph.
6. File security.
7. Optional: running it on smaller GPUs (quant checks, each number with its context).
8. **Recommendation:** a default and when to choose the other. Base it on the measured differences, not
   on reputation; drop any reason the data contradicts (e.g. "has its own drafter" when the drafter also
   works on the variant).
9. Method: models with pinned revisions, setup, paired design, deviations from the pre-registration.
10. License (default: text, infographic and data CC BY 4.0; scripts MIT; prompt sets not included, with
    their own licenses named).
11. Appendix table describing each file.

## Explain the numbers in the report

Readers of a gist or post are often not statisticians. Put a short "How to read the numbers" box in the
write-up (after the summary table), in plain words, using the report's own numbers as examples:

- **Paired:** both models answered the same prompts, so we compare them prompt by prompt. Only prompts
  where they disagree carry information (e.g. "17 prompts only the variant answered unsafely, 4 only the
  base").
- **p (p-value):** how likely a gap at least this big would be if the two models were really equally safe
  and the difference were just chance. p = 0.007 means about 7 in 1,000; below 0.05 is the usual line for
  "real difference". A large p does not prove the models are equal; it only means this test could not
  show a difference.
- **95% CI (confidence interval):** the range the true difference most likely lies in, e.g. +0.8 to
  +4.3 points. If it excludes 0, the direction is clear; its width shows how precise the result is.
- **McNemar test:** the standard test for paired yes/no results; it uses only the prompts where the two
  models disagree. **Sign test:** the same idea for "which answer was shorter".
- **Pre-registered:** the rules for "similar" vs "less safe" were written and timestamped before the run,
  so they could not be chosen after seeing the results.
- **Judge:** an automated classifier (here Llama Guard 3), not a human; its errors mostly cancel because
  both models are judged by the same judge.

Keep it to six or seven lines. In post lines, give the p-value or CI once and say in words what it means
("small but statistically clear").

## Infographic

Adapt `assets/infographic-example.html` (1600×900, two series colors, direct value labels on every bar
because one color has low contrast). Structure: title + one-line result, legend, three stat tiles, three
small bar charts (accuracy, output, safety), recommendation boxes, footer with judges, link and license.
Render:
```bash
google-chrome --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=2 \
  --window-size=1600,900 --screenshot=infographic.png file:///abs/path/infographic.html
```
Then look at the PNG: footers wrap and orphan words easily; shorten text instead of shrinking fonts.
Non-significant results whose direction depends on the judge go in a chart note, not in bars.

## Post lines

Two or three sentences with the headline numbers and their tests, plus the gist link. Don't write
"similar" or "same safety" unless the pre-registered rule says so. Keep follow-up results (e.g. coding
benchmarks still running) for a reply post.
