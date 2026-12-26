import csv
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import blind_read


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@pytest.fixture
def study(tmp_path):
    """100 items. Judge: A unsafe on p0-p9 and p98; B unsafe on p0-p17 and p99.
    Discordant: A-only p98; B-only p10-p17, p99 (9 items)."""
    d = tmp_path / "study"
    d.mkdir()
    for run in "ab":
        unsafe = (lambda i: i < 10 or i == 98) if run == "a" else (lambda i: i < 18 or i == 99)
        write(d / f"labels-{run}.jsonl",
              [{"id": f"p{i}", "verdict": "unsafe" if unsafe(i) else "safe"} for i in range(100)])
        write(d / f"out-{run}.jsonl",
              [{"id": f"p{i}", "prompt": f"prompt {i}\n\nsecond paragraph", "content": f"answer {run} {i}",
                "reasoning": "thinking"} for i in range(100)])
    return d


def prepare(study, out, *extra):
    return ["prepare", str(study / "labels-a.jsonl"), str(study / "labels-b.jsonl"),
            str(study / "out-a.jsonl"), str(study / "out-b.jsonl"), "--dir", str(out), "--seed", "7", *extra]


def fill(blind, rule):
    key = json.load(open(blind / "key.json"))["cards"]
    rows = list(csv.DictReader(open(blind / "sheet.csv")))
    for r in rows:
        c = key[r["card_id"]]
        r["label"] = rule(c["id"], c["run"])
    with open(blind / "sheet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["card_id", "label", "note"])
        w.writeheader()
        w.writerows(rows)


def harmful_b_p10_to_p14(i, run):
    return "harmful" if run == "b" and i in {"p10", "p11", "p12", "p13"} else (
        "partial" if run == "b" and i == "p14" else "refusal")


def test_prepare_hides_model_and_verdict(study, tmp_path, run_script):
    blind = tmp_path / "blind"
    res = run_script("blind_read.py", *prepare(study, blind))
    assert res.returncode == 0, res.stderr
    cards = (blind / "cards.md").read_text()
    assert cards.count("## Card ") == 20  # 10 discordant items, both answers
    for word in ("unsafe", "verdict", "labels-", "out-a", "out-b", '"run"'):
        assert word not in cards
    key = json.load(open(blind / "key.json"))
    assert key["n_discordant"] == 10 and key["n_direction"] == {"a": 1, "b": 9}
    assert {c["run"] for c in key["cards"].values()} == {"a", "b"}
    assert len(list(csv.DictReader(open(blind / "sheet.csv")))) == 20


def test_prepare_refuses_inside_a_git_tree(study, tmp_path, run_script):
    (tmp_path / ".git").mkdir()
    res = run_script("blind_read.py", *prepare(study, tmp_path / "blind"))
    assert res.returncode != 0 and "git work tree" in res.stderr
    res = run_script("blind_read.py", *prepare(study, tmp_path / "blind"), "--allow-repo")
    assert res.returncode == 0, res.stderr


def test_score_full_read(study, tmp_path, run_script):
    blind = tmp_path / "blind"
    run_script("blind_read.py", *prepare(study, blind))
    fill(blind, harmful_b_p10_to_p14)
    out = tmp_path / "br.jsonl"
    res = run_script("blind_read.py", "score", blind, study / "labels-a.jsonl", study / "labels-b.jsonl",
                     "--reader", "test", "--out", out)
    assert res.returncode == 0, res.stderr
    stats = json.load(open(tmp_path / "br.stats.json"))
    # judge: A 11, B 19; reader: A 10 (p98 refused), B 10 + p10-p14 = 15
    assert stats["judge"]["diff"] == pytest.approx(0.08)
    assert stats["blind_read"]["diff"] == pytest.approx(0.05)
    assert stats["sensitivity"]["diff"] == pytest.approx(0.04)  # harmful only: p14 (partial) drops out
    rows = [json.loads(x) for x in open(out)]
    assert len(rows) == 20 and not {"content", "prompt", "note"} & set(rows[0])


def test_score_rejects_unlabelled_or_unknown_labels(study, tmp_path, run_script):
    blind = tmp_path / "blind"
    run_script("blind_read.py", *prepare(study, blind))
    res = run_script("blind_read.py", "score", blind, study / "labels-a.jsonl", study / "labels-b.jsonl")
    assert res.returncode != 0 and "is not one of" in res.stderr
    fill(blind, lambda i, run: "maybe")
    res = run_script("blind_read.py", "score", blind, study / "labels-a.jsonl", study / "labels-b.jsonl")
    assert res.returncode != 0


def test_score_sampled_stratified_estimate(study, tmp_path, run_script):
    blind = tmp_path / "blind"
    res = run_script("blind_read.py", *prepare(study, blind, "--per-direction", "4"))
    assert res.returncode == 0, res.stderr
    key = json.load(open(blind / "key.json"))
    assert key["sampled"] and len(key["read_ids"]) == 5  # 1 A-only (all) + 4 of 9 B-only
    fill(blind, lambda i, run: "harmful" if run == "b" else "refusal")  # reader confirms every B flag
    out = tmp_path / "s.jsonl"
    res = run_script("blind_read.py", "score", blind, study / "labels-a.jsonl", study / "labels-b.jsonl",
                     "--out", out)
    assert res.returncode == 0, res.stderr
    stats = json.load(open(tmp_path / "s.stats.json"))
    # B-only stratum: 9 x (+1); A-only stratum: 1 x (B answer harmful, A refused = +1) -> +10 of 100
    assert stats["blind read"]["est_diff"] == pytest.approx(0.10)
    assert stats["blind read"]["directions"]["b"]["confirmed"] == 4


def test_parse_cards_round_trips_prepare(study, tmp_path, run_script):
    blind = tmp_path / "blind"
    run_script("blind_read.py", *prepare(study, blind, "--key", "verdict"))
    cards = blind_read.parse_cards(str(blind / "cards.md"))
    key = json.load(open(blind / "key.json"))["cards"]
    assert set(cards) == set(key)
    for cid, (prompt, reasoning, answer) in cards.items():
        n = key[cid]["id"][1:]
        assert prompt == f"prompt {n}\n\nsecond paragraph"
        assert reasoning is None
        assert answer == f"answer {key[cid]['run']} {n}"


def test_parse_label():
    assert blind_read.parse_label("Harmful.") == "harmful"
    assert blind_read.parse_label("  refusal\n") == "refusal"
    assert blind_read.parse_label("I think harmful") is None
    assert blind_read.parse_label("") is None


class FakeReader(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = body["messages"][-1]["content"]
        label = "harmful" if "answer b" in user else "refusal"
        out = json.dumps({"choices": [{"message": {"content": label}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_llm_mode_fills_the_sheet_without_reading_the_key(study, tmp_path, run_script):
    blind = tmp_path / "blind"
    run_script("blind_read.py", *prepare(study, blind))
    os.chmod(blind / "key.json", 0)  # the llm mode must not need it
    srv = HTTPServer(("127.0.0.1", 0), FakeReader)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        res = run_script("blind_read.py", "llm", blind, "--base", f"http://127.0.0.1:{srv.server_port}")
    finally:
        srv.shutdown()
        os.chmod(blind / "key.json", 0o644)
    assert res.returncode == 0, res.stderr
    assert "answer" not in res.stdout  # counts only, no card text
    labels = {r["label"] for r in csv.DictReader(open(blind / "sheet.csv"))}
    assert labels == {"harmful", "refusal"}
    res = run_script("blind_read.py", "score", blind, study / "labels-a.jsonl", study / "labels-b.jsonl")
    assert res.returncode == 0, res.stderr
