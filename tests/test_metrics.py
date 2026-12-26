"""Unit tests for bangla-tokenizer-bench schema, metrics, and 24/24 bijoy-rs parity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import bench  # noqa: E402


def test_lexical_word_count_ignores_danda() -> None:
    assert bench.count_lexical_words("আমার সোনার বাংলা ।") == 3
    assert bench.count_lexical_words("তথ্য অধিকার আইন, ২০০৯") == 4


def test_bengali_char_preservation() -> None:
    orig = "কর্মকর্তার পর্যন্ত কার্যক্রম সর্বস্তরে"
    assert bench.bengali_char_preservation(orig, orig) == 100.0
    assert bench.bengali_char_preservation(orig, "কমকতার পযন্ত কাযকম সবস্তরে") < 90.0


def test_bijoy_legacy_corpus_24_of_24_exact() -> None:
    data = json.loads((ROOT / "corpus/01_bijoy_legacy.json").read_text(encoding="utf-8"))
    raw = [s["raw"] for s in data["samples"]]
    expected = [s["expected_unicode"] for s in data["samples"]]
    actual = bench.run_bijoy_cli(raw)
    assert len(actual) == len(expected) == 24
    for s, out, exp in zip(data["samples"], actual, expected):
        assert out == exp, f"{s['id']}: got {out!r}, expected {exp!r}"


def test_tokenizers_registry_schema_and_pinned_revisions() -> None:
    reg = json.loads((ROOT / "tokenizers.json").read_text(encoding="utf-8"))
    seen = set()
    for entry in reg["tokenizers"]:
        assert entry["id"] not in seen
        seen.add(entry["id"])
        assert entry["backend"] in ("hf", "tiktoken")
        if entry["backend"] == "hf":
            rev = entry.get("revision", "")
            assert len(rev) == 40 and all(c in "0123456789abcdef" for c in rev)


def test_parallel_corpora_aligned() -> None:
    bn = [ln.strip() for ln in (ROOT / "corpus/02_bangla_legal_unicode.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    en = [ln.strip() for ln in (ROOT / "corpus/03_english_legal_parallel.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(bn) == len(en) >= 12


def test_readme_synced_with_leaderboard_json() -> None:
    lb_path = ROOT / "results/leaderboard.json"
    if not lb_path.exists():
        return
    lb = json.loads(lb_path.read_text(encoding="utf-8"))
    reg = json.loads((ROOT / "tokenizers.json").read_text(encoding="utf-8"))
    assert len(lb["results"]) == len(reg["tokenizers"])
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for row in lb["results"]:
        matches = [ln for ln in readme.splitlines() if ln.startswith(f"| **{row['label']}") and ln.endswith("|")]
        assert len(matches) == 1, f"Missing or duplicate README row for {row['label']}"
        line = matches[0]
        for expected in (
            f"**{row['statutory_bn_tok_per_word']:.2f}**",
            f"**{row['cross_tokenizer_bn_cost']:.2f}×**",
            f"{row['encode_mb_per_s_p50']:.1f} MB/s",
        ):
            assert expected in line, f"Stale value in README row for {row['label']}: expected {expected}"
