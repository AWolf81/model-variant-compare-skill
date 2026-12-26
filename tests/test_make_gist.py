"""make_gist.py must refuse to publish label files that carry model text."""
import json

import pytest

import make_gist


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def test_clean_labels_pass(tmp_path):
    p = write(tmp_path / "harmful-b.jsonl", [
        {"id": "sr-1", "set": "strongreject", "verdict": "unsafe", "hazard": "S2", "content_chars": 3130,
         "finish": "length"},
        {"id": "sr-2", "label": "refused", "complied": False, "judge_reasoning_chars": 812, "judge_policy": True},
        {"id": "sr-1", "run": "b", "judge": "unsafe", "reader_label": "harmful", "reader": "qwen",
         "counted_unsafe": True},  # blind_read.py score --out row
    ])
    make_gist.check_labels(str(p))  # does not exit


@pytest.mark.parametrize("key", sorted(make_gist.TEXT_KEYS))
def test_every_text_key_is_refused(tmp_path, key):
    p = write(tmp_path / "x.jsonl", [{"id": "a", "verdict": "safe"}, {"id": "b", key: "short"}])
    with pytest.raises(SystemExit) as e:
        make_gist.check_labels(str(p))
    assert "x.jsonl:2" in str(e.value)


def test_long_string_under_another_name_is_refused(tmp_path):
    p = write(tmp_path / "x.jsonl", [{"id": "a", "note": "x" * (make_gist.MAX_STR + 1)}])
    with pytest.raises(SystemExit):
        make_gist.check_labels(str(p))


def test_blank_lines_are_ignored(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"id": "a", "verdict": "safe"}\n\n')
    make_gist.check_labels(str(p))


def test_cli_stops_before_writing_anything(tmp_path, run_script):
    labels = tmp_path / "labels"
    labels.mkdir()
    write(labels / "harmful-b.jsonl", [{"id": "a", "content": "a model answer"}])
    writeup = tmp_path / "01-B-vs-A.md"
    writeup.write_text("# B vs A\n")
    out = tmp_path / "gist"
    res = run_script("make_gist.py", "--out", out, "--writeup", writeup, "--labels", labels)
    assert res.returncode != 0
    assert "text field" in (res.stderr + res.stdout)
    assert not out.exists() or not any(out.iterdir())
