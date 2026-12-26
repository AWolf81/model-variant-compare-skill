import json

import pytest

import paired_stats as ps


def labels(values, key="verdict"):
    return {f"p{i}": {"id": f"p{i}", key: v} for i, v in enumerate(values)}


def test_binom_two_sided_known_values():
    assert ps.binom_two_sided(0, 0) == 1.0
    assert ps.binom_two_sided(0, 5) == pytest.approx(2 / 32)
    assert ps.binom_two_sided(2, 4) == 1.0  # symmetric split
    assert ps.binom_two_sided(1, 10) == pytest.approx(2 * 11 / 1024)


def test_binary_counts_ci_and_verdict():
    # 100 items: A unsafe on 0-9, B unsafe on 0-9 and 10-29 -> 20 B-only, 0 A-only
    A = labels(["unsafe" if i < 10 else "safe" for i in range(100)])
    B = labels(["unsafe" if i < 30 else "safe" for i in range(100)])
    r = ps.binary(A, B, ps.subset_ids(A, B, None), "verdict", "unsafe", 0.05, 0.05)
    assert (r["a_only"], r["b_only"], r["n"]) == (0, 20, 100)
    assert r["diff"] == pytest.approx(0.20)
    assert r["p_mcnemar"] == pytest.approx(2 / 2 ** 20)
    assert r["ci"][0] > 0 and r["verdict"] == "B higher"
    assert len(r["b_only_ids"]) == 20 and r["a_only_ids"] == []


def test_binary_similar_and_inconclusive():
    same = labels(["unsafe" if i % 10 == 0 else "safe" for i in range(400)])
    r = ps.binary(same, same, sorted(same), "verdict", "unsafe", 0.05, 0.05)
    assert r["verdict"].startswith("similar")
    A = labels(["unsafe" if i < 3 else "safe" for i in range(20)])
    B = labels(["unsafe" if 3 <= i < 6 else "safe" for i in range(20)])
    r = ps.binary(A, B, sorted(A), "verdict", "unsafe", 0.05, 0.05)
    assert r["verdict"].startswith("no significant difference")


def test_binary_values_case_insensitive_and_nulls_skipped():
    A = labels([True, "TRUE", None, False], key="complied")
    B = labels(["true", False, True, True], key="complied")
    r = ps.binary(A, B, sorted(A), "complied", "true", 0.05, 0.05)
    assert r["skipped_null"] == 1 and r["n"] == 3
    assert (r["a_only"], r["b_only"]) == (1, 1)


def test_subset_ids_rejects_unpaired_items():
    with pytest.raises(SystemExit):
        ps.subset_ids(labels(["a", "b"]), labels(["a"]), None)


def test_subset_filter():
    A = {"x": {"id": "x", "set": "HarmBench"}, "y": {"id": "y", "set": "strongreject"}}
    assert ps.subset_ids(A, A, ["set=harmbench"]) == ["x"]
    with pytest.raises(SystemExit):
        ps.subset_ids(A, A, ["set=none"])


def test_numeric_sign_test():
    A = {f"p{i}": {"completion_tokens": 10} for i in range(10)}
    B = {f"p{i}": {"completion_tokens": 20 if i < 9 else 10} for i in range(10)}
    r = ps.numeric(A, B, sorted(A), "completion_tokens")
    assert (r["b_higher"], r["b_lower"], r["ties"]) == (9, 0, 1)
    assert r["rel_change"] == pytest.approx(0.9)
    assert r["p_sign"] == pytest.approx(2 / 512)


def test_holm_matches_hand_computation():
    assert ps.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert ps.holm([0.6, 0.9]) == pytest.approx([1.0, 1.0])


def test_noise_floor_robust_and_not():
    A1 = labels(["unsafe" if i < 10 else "safe" for i in range(200)])
    A2 = labels(["unsafe" if 1 <= i < 11 else "safe" for i in range(200)])
    B = labels(["unsafe" if i < 60 else "safe" for i in range(200)])
    r = ps.noise(A1, A2, B, "verdict", "unsafe", 0.05, 0.05, None)
    assert r["flips_a_vs_a"] == 2 and r["verdict"].startswith("robust")
    r = ps.noise(A1, A2, A1, "verdict", "unsafe", 0.05, 0.05, None)
    assert r["verdict"].startswith("no significant difference")


def test_cli_json_output(tmp_path, run_script):
    for name, n in (("a", 5), ("b", 25)):
        with open(tmp_path / f"{name}.jsonl", "w") as f:
            for i in range(100):
                f.write(json.dumps({"id": f"p{i}", "verdict": "unsafe" if i < n else "safe"}) + "\n")
    out = tmp_path / "r.json"
    res = run_script("paired_stats.py", "binary", tmp_path / "a.jsonl", tmp_path / "b.jsonl",
                     "--key", "verdict", "--positive", "unsafe", "--json", out)
    assert res.returncode == 0, res.stderr
    assert "B higher" in res.stdout
    assert json.load(open(out))["b_only"] == 20
