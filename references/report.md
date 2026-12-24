# Report layout

The reference report is a secret GitHub gist (link-shareable, timestamped history). Gist files sort
alphabetically, so number them.

## Files

| File | Content |
|---|---|
| `01-<Variant>-vs-<Base>.md` | the write-up (below) |
| `02-infographic.png` | 1600×900 rendered at 2× (3200×1800) |
| `Appendix01-preregistration.md` | committed before the run |
| `Appendix02-summary.json` | output of the analysis |
| `Appendix03…` | per-item labels per model (ids, labels, lengths; no text) |
| `Appendix0N-<script>` | scripts as run (note any renaming for ordering) |
| `Appendix0M-infographic.html` | infographic source |

Embed the image with the raw URL `https://gist.githubusercontent.com/<user>/<id>/raw/02-infographic.png`;
the CDN caches it for a few minutes after a push. Verify with a `<commit>`-pinned raw URL.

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
