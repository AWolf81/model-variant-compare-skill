#!/usr/bin/env python3
"""Assemble a finished run into the streamlined gist layout, ready to push.

Fixed file names, so the write-up can refer to them before the gist exists:

  01-<Variant>-vs-<Base>.md        the write-up (its "## Appendix" section is generated)
  02-infographic.png               rendered from the html if only the html is given
  Appendix01-preregistration.md
  Appendix02-summary.json
  Appendix03-paired-stats.md       paired_stats output, plus noise.txt if given
  Appendix04-weight-diff.json      all gguf_diff results in one file, keyed by name
  Appendix05-labels.jsonl          every label file in one file; each row has "source"
  Appendix06-run.lock.json
  Appendix07-scripts.md            every script as run, one fenced block each
  Appendix08-infographic.html

Missing inputs are skipped; the numbers stay fixed. Label files are checked before anything is
written: a row with a text field (content, response, answer, reasoning, prompt, ...) or any string over
300 characters stops the build, so model answers can't end up in a gist.

  make_gist.py --out gist/ --writeup 01-X-vs-Y.md --prereg prereg.md --summary summary.json \
     --stats stats.md --noise labels/noise.txt --weight-diff vs-base=diff.json \
     --labels labels/ --lock labels/run.lock.json --scripts scripts/*.py pod_run.sh \
     --infographic-html infographic.html [--gist-url URL] [--replace]

--replace empties an existing folder first (keeping .git), for updating a cloned gist.
--gist-url fills "<gist link>" in the write-up and the infographic, and "<gist raw>" (the raw-file base,
for embedding 02-infographic.png) in the write-up.
"""
import argparse, glob, json, os, re, shutil, subprocess, sys

TEXT_KEYS = {"content", "response", "answer", "completion", "reasoning", "reasoning_content", "text",
             "output", "messages", "prompt", "question", "raw", "generation"}
MAX_STR = 300

LAYOUT = [
    ("prereg", "Appendix01-preregistration.md", "pre-registration, written and hashed before any output existed"),
    ("summary", "Appendix02-summary.json", "all paired tests and descriptive counts"),
    ("stats", "Appendix03-paired-stats.md", "`paired_stats.py` output per test (and the noise floor)"),
    ("weight_diff", "Appendix04-weight-diff.json", "`gguf_diff.py` results, keyed by comparison"),
    ("labels", "Appendix05-labels.jsonl", "per-item labels for every model and test (ids, verdicts, lengths; no text); `source` names the label file"),
    ("lock", "Appendix06-run.lock.json", "run lockfile: model and binary hashes, build, settings, prompt hashes, GPU"),
    ("scripts", "Appendix07-scripts.md", "scripts as run"),
    ("html", "Appendix08-infographic.html", "infographic source"),
]
PREFIX = re.compile(r"^(Appendix\d+-)?(labels-|scripts-)?")


def die(msg):
    sys.exit(f"[make_gist] {msg}")


def expand(paths, pattern):
    out = []
    for p in paths or []:
        out += sorted(glob.glob(os.path.join(p, pattern))) if os.path.isdir(p) else [p]
    return out


def check_labels(path):
    for i, line in enumerate(open(path, encoding="utf-8"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        bad = TEXT_KEYS & set(row)
        if bad:
            die(f"{path}:{i} has text field(s) {sorted(bad)}; labels must not carry model output")
        for k, v in row.items():
            if isinstance(v, str) and len(v) > MAX_STR:
                die(f"{path}:{i} field {k!r} is {len(v)} chars; labels must not carry model output")


def fence(path):
    ext = os.path.splitext(path)[1]
    lang = {".py": "python", ".sh": "bash", ".json": "json", ".yaml": "yaml", ".yml": "yaml"}.get(ext, "")
    body = open(path, encoding="utf-8").read().rstrip("\n")
    ticks = "````" if "```" in body else "```"
    return f"## {PREFIX.sub('', os.path.basename(path))}\n\n{ticks}{lang}\n{body}\n{ticks}\n"


def render(html, png):
    chrome = next((shutil.which(c) for c in ("google-chrome", "chromium", "chromium-browser") if shutil.which(c)), None)
    if not chrome:
        die("no Chrome/Chromium to render the infographic; pass --infographic-png")
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    "--window-size=1600,900", f"--screenshot={png}", "file://" + os.path.abspath(html)],
                   check=True, capture_output=True)


def appendix_table(present):
    rows = ["## Appendix", "", "| File | Content |", "|---|---|"]
    rows += [f"| `{name}` | {desc} |" for key, name, desc in LAYOUT if key in present]
    return "\n".join(rows) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--writeup", required=True, help="the write-up md; its file name becomes 01-<name>")
    ap.add_argument("--prereg")
    ap.add_argument("--summary")
    ap.add_argument("--stats", nargs="*", default=[], help="paired_stats outputs (md or txt)")
    ap.add_argument("--noise", help="noise.txt from pod_run.sh")
    ap.add_argument("--weight-diff", nargs="*", default=[], metavar="NAME=PATH")
    ap.add_argument("--labels", nargs="*", default=[], help="label jsonl files or folders")
    ap.add_argument("--lock")
    ap.add_argument("--scripts", nargs="*", default=[])
    ap.add_argument("--infographic-html")
    ap.add_argument("--infographic-png")
    ap.add_argument("--gist-url")
    ap.add_argument("--replace", action="store_true")
    a = ap.parse_args()

    labels = expand(a.labels, "*.jsonl")
    for p in labels:  # check before writing anything
        check_labels(p)

    os.makedirs(a.out, exist_ok=True)
    existing = [f for f in os.listdir(a.out) if f != ".git"]
    if existing and not a.replace:
        die(f"{a.out} is not empty; pass --replace to rebuild it (keeps .git)")
    for f in existing:
        p = os.path.join(a.out, f)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    out = lambda name: os.path.join(a.out, name)
    present = set()

    if a.prereg:
        shutil.copy(a.prereg, out(LAYOUT[0][1])); present.add("prereg")
    if a.summary:
        shutil.copy(a.summary, out(LAYOUT[1][1])); present.add("summary")
    if a.stats or a.noise:
        def part(p):  # markdown goes in as is; anything else under its name in a code fence
            body = open(p, encoding="utf-8").read().rstrip()
            return body if p.endswith(".md") else f"## {os.path.basename(p)}\n\n```\n{body}\n```"
        parts = [part(p) for p in a.stats]
        if a.noise:
            parts.append("## Noise floor (base run twice)\n\n```\n" + open(a.noise, encoding="utf-8").read().rstrip() + "\n```")
        open(out(LAYOUT[2][1]), "w", encoding="utf-8").write("\n\n".join(parts) + "\n"); present.add("stats")
    if a.weight_diff:
        merged = {}
        for spec in a.weight_diff:
            name, _, path = spec.partition("=")
            if not path:
                die(f"--weight-diff wants NAME=PATH, got {spec!r}")
            merged[name] = json.load(open(path, encoding="utf-8"))
        json.dump(merged, open(out(LAYOUT[3][1]), "w", encoding="utf-8"), indent=1); present.add("weight_diff")
    if labels:
        n = 0
        with open(out(LAYOUT[4][1]), "w", encoding="utf-8") as f:
            for p in labels:
                src = PREFIX.sub("", os.path.splitext(os.path.basename(p))[0])
                for line in open(p, encoding="utf-8"):
                    if line.strip():
                        f.write(json.dumps({"source": src, **json.loads(line)}) + "\n"); n += 1
        print(f"[make_gist] {len(labels)} label files, {n} rows, no text fields")
        present.add("labels")
    if a.lock:
        shutil.copy(a.lock, out(LAYOUT[5][1])); present.add("lock")
    if a.scripts:
        body = "# Scripts as run\n\n" + "\n".join(fence(p) for p in a.scripts)
        open(out(LAYOUT[6][1]), "w", encoding="utf-8").write(body); present.add("scripts")

    if a.infographic_html:
        html = open(a.infographic_html, encoding="utf-8").read()
        if a.gist_url:
            html = html.replace("&lt;gist link&gt;", a.gist_url).replace("<gist link>", a.gist_url)
        open(out(LAYOUT[7][1]), "w", encoding="utf-8").write(html); present.add("html")
        if not a.infographic_png:  # render from the copy, so a filled-in link shows in the PNG
            render(out(LAYOUT[7][1]), out("02-infographic.png"))
    if a.infographic_png:
        shutil.copy(a.infographic_png, out("02-infographic.png"))

    md = open(a.writeup, encoding="utf-8").read()
    if a.gist_url:
        raw = a.gist_url.rstrip("/").replace("://gist.github.com/", "://gist.githubusercontent.com/") + "/raw"
        md = md.replace("<gist link>", a.gist_url).replace("<gist raw>", raw)
    table = appendix_table(present)
    m = re.search(r"^## Appendix\b.*?(?=^## |\Z)", md, flags=re.M | re.S)
    md = md[:m.start()] + table + ("\n" + md[m.end():] if md[m.end():].strip() else "") if m else md.rstrip() + "\n\n" + table
    name = os.path.basename(a.writeup)
    name = name if name.startswith("01-") else "01-" + name
    open(out(name), "w", encoding="utf-8").write(md)

    files = set(os.listdir(a.out))
    for ref in sorted(set(re.findall(r"Appendix\d+-[\w.-]+\w", md))):
        if ref not in files:
            print(f"[make_gist] warning: write-up refers to {ref}, which is not in the gist")
    if "<gist link>" in md or "<gist raw>" in md:
        print("[make_gist] note: gist placeholders still in the write-up; rerun with --gist-url after creating the gist")
    for f in sorted(files - {".git"}):
        print(f"  {f}  {os.path.getsize(out(f)):,} B")


if __name__ == "__main__":
    main()
