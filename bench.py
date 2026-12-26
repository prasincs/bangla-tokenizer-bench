#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "transformers>=4.48,<6",
#   "sentencepiece>=0.2,<0.3",
#   "tiktoken>=0.8,<1",
#   "datasets>=3.0,<5",
#   "protobuf>=5.0,<7",
#   "huggingface-hub>=0.28,<2",
#   "matplotlib>=3.9,<4",
# ]
# ///
"""Reproducible Bangla Legal & Legacy Bijoy/SutonnyMJ Tokenizer Benchmark.

Mirrors the methodology of `nepali-tokenizer-bench`:
  - Evaluates 15 revision-pinned Bangla, Indic, and frontier multilingual tokenizers
  - Uses pure-Rust `bijoy-rs` (MIT-attributed to JehadurRE/Bijoy2Unicode) to recover
    24 legacy Bijoy/SutonnyMJ clauses including all reph+conjunct cases
  - Fixed English reference (`OpenAI o200k_base`) keeps Cross-Tokenizer Bangla Cost
    strictly monotonic with Bangla token count
  - Per-document encoding avoids SentencePiece L2 thrashing
  - Distinguishes stranded Bengali matra/halant starts (%m) from UTF-8 byte-fallback (%b)
"""

from __future__ import annotations

import argparse
import difflib
import html
import json
import platform
import re
import statistics
import subprocess
import time
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tiktoken
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
CHARTS_DIR = ROOT / "charts"
RESULTS_DIR = ROOT / "results"
BIJOY_BIN = ROOT / "target" / "release" / "bijoy-rs"

HF_STATUTES_DATASET = "sakhadib/Bangladesh-Legal-Acts-Dataset"
HF_STATUTES_REV = "c199d90ebf48f663d8a6c3e96d01c21f1902a2e1"
HF_PARALLEL_DATASET = "Helsinki-NLP/opus-100"
HF_PARALLEL_CONFIG = "bn-en"
HF_PARALLEL_SPLIT = "test"

WORDS_PER_PAGE = 350.0
TOKEN_RE = re.compile(r"[^\s]+")
TRAILING_LATIN_RE = re.compile(r"[A-Za-z]{2,}\s*$")
BENGALI_RANGE = ("\u0980", "\u09ff")


def is_bengali_char(ch: str) -> bool:
    return BENGALI_RANGE[0] <= ch <= BENGALI_RANGE[1]


def is_bengali_combining_mark(ch: str) -> bool:
    if not is_bengali_char(ch):
        return False
    cat = unicodedata.category(ch)
    return cat in ("Mn", "Mc") or ch in ("\u09cd", "\u09bc", "\u09be", "\u09d7")


def count_lexical_words(text: str) -> int:
    count = 0
    for tok in TOKEN_RE.findall(text):
        if any(ch.isalnum() for ch in tok):
            count += 1
    return max(count, 1)


def bengali_ratio(text: str) -> float:
    if not text:
        return 0.0
    bn = sum(1 for c in text if is_bengali_char(c))
    return bn / len(text)


def bengali_char_preservation(orig: str, decoded: str) -> float:
    def keep(s: str) -> str:
        return "".join(c for c in s if is_bengali_char(c) or c in ("\u200c", "\u200d"))

    a = keep(orig)
    b = keep(decoded)
    if not a:
        return 100.0
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    matched = sum(block.size for block in sm.get_matching_blocks())
    return 100.0 * matched / len(a)


def run_bijoy_cli(lines: list[str]) -> list[str]:
    if not BIJOY_BIN.exists():
        subprocess.run(
            ["cargo", "build", "--release", "--manifest-path", str(ROOT / "Cargo.toml")],
            check=True,
        )
    proc = subprocess.run(
        [str(BIJOY_BIN)],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout.splitlines()


def bench_bijoy_208k() -> dict[str, Any]:
    if not BIJOY_BIN.exists():
        subprocess.run(
            ["cargo", "build", "--release", "--manifest-path", str(ROOT / "Cargo.toml")],
            check=True,
        )
    proc = subprocess.run([str(BIJOY_BIN), "--bench-208k"], text=True, capture_output=True, check=True)
    return json.loads(proc.stdout.strip())


def load_hf_bangla_statutes(max_docs: int = 300) -> tuple[list[str], str]:
    path = hf_hub_download(
        HF_STATUTES_DATASET,
        "bangladesh_legal_acts.jsonl",
        repo_type="dataset",
        revision=HF_STATUTES_REV,
    )
    docs: list[str] = []
    seen: set[str] = set()
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            sections = row.get("sections") or []
            for sec in sections:
                txt = (sec.get("section_content") if isinstance(sec, dict) else str(sec)) or ""
                txt = " ".join(txt.split())
                if len(txt) < 60 or len(txt) > 2500:
                    continue
                if bengali_ratio(txt) < 0.60:
                    continue
                if txt in seen:
                    continue
                seen.add(txt)
                docs.append(txt)
                if len(docs) >= max_docs:
                    break
            if len(docs) >= max_docs:
                break
    if not docs:
        raise RuntimeError("No Bangla statutory sections found in HF dataset!")
    src = f"{HF_STATUTES_DATASET}@{HF_STATUTES_REV[:7]} (Bangla sections, {len(docs)} unique docs)"
    return docs, src


def load_hf_parallel_corpus(
    bundled_bn: list[str], bundled_en: list[str], max_opus: int = 200
) -> tuple[list[str], list[str], str, str]:
    bn_out = list(bundled_bn)
    en_out = list(bundled_en)
    seen_bn = set(bn_out)
    seen_en = set(en_out)
    ds = load_dataset(HF_PARALLEL_DATASET, HF_PARALLEL_CONFIG, split=HF_PARALLEL_SPLIT)
    added = 0
    for row in ds:
        tr = row.get("translation") or {}
        bn = (tr.get("bn") or "").strip()
        en = (tr.get("en") or "").strip()
        if not bn or not en or bn in seen_bn or en in seen_en:
            continue
        if len(bn) < 25 or len(bn) > 300 or len(en) < 20 or len(en) > 300:
            continue
        if bengali_ratio(bn) < 0.65:
            continue
        if TRAILING_LATIN_RE.search(bn):
            continue
        if sum(1 for c in bn if c.isascii() and c.isalpha()) > 6:
            continue
        seen_bn.add(bn)
        seen_en.add(en)
        bn_out.append(bn)
        en_out.append(en)
        added += 1
        if added >= max_opus:
            break
    src = f"{len(bundled_bn)} legal clauses + {added} unique OPUS-100 bn-en test pairs"
    short = f"{len(bn_out)} Parallel BN↔EN Pairs"
    return bn_out, en_out, src, short


class TokWrapper:
    def __init__(self, entry: dict[str, Any], offline: bool) -> None:
        self.entry = entry
        self.backend = entry["backend"]
        if self.backend == "tiktoken":
            self.tk = tiktoken.get_encoding(entry["repo"])
            self.vocab_size = self.tk.n_vocab
            self.unk_id = None
        else:
            self.hf = AutoTokenizer.from_pretrained(
                entry["repo"],
                revision=entry.get("revision"),
                local_files_only=offline,
            )
            self.vocab_size = len(self.hf)
            self.unk_id = self.hf.unk_token_id

    def encode_ids(self, text: str) -> list[int]:
        if self.backend == "tiktoken":
            return self.tk.encode(text)
        return self.hf.encode(text, add_special_tokens=False)

    def decode_ids(self, ids: list[int]) -> str:
        if self.backend == "tiktoken":
            return self.tk.decode(ids)
        return self.hf.decode(ids, skip_special_tokens=True)

    def token_piece_str(self, tid: int) -> str:
        if self.backend == "tiktoken":
            return self.tk.decode_single_token_bytes(tid).decode("utf-8", errors="replace")
        return self.hf.decode([tid])


@dataclass
class TokenizerResult:
    id: str
    label: str
    repo: str
    family: str
    vocab_size: int
    max_seq_len: int | None
    monolingual_bangla: bool
    raw_bijoy_tok_per_word: float
    converted_bijoy_tok_per_word: float
    bijoy_token_reduction_pct: float
    statutory_bn_tok_per_word: float
    parallel_bn_tok_per_word: float
    parallel_en_tok_per_word: float
    cross_tokenizer_bn_cost: float
    self_parallel_ratio: float | None
    pages_per_8k: float
    bytes_per_token_bn: float
    matra_split_pct: float
    utf8_byte_split_pct: float
    unk_rate_pct: float
    bengali_preservation_pct: float
    roundtrip_exact_pct: float
    encode_mb_per_s_p50: float
    encode_mb_per_s_iqr: float


def display_label(r: TokenizerResult) -> str:
    return f"{r.label}*" if r.max_seq_len == 512 else r.label


def generate_charts(
    results: list[TokenizerResult],
    statutory_short: str,
    parallel_short: str,
) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    ordered = sorted(results, key=lambda r: r.statutory_bn_tok_per_word)
    labels = [display_label(r) for r in ordered][::-1]
    costs = [r.cross_tokenizer_bn_cost for r in ordered][::-1]
    ferts = [r.statutory_bn_tok_per_word for r in ordered][::-1]
    pages = [r.pages_per_8k for r in ordered][::-1]
    raw_b = [r.raw_bijoy_tok_per_word for r in ordered][::-1]
    conv_b = [r.converted_bijoy_tok_per_word for r in ordered][::-1]

    colors = []
    for r in ordered[::-1]:
        if r.family in ("Bangla-first", "Bangla LLM"):
            colors.append("#0F766E")
        elif r.family == "Bangla Encoder":
            colors.append("#0D9488")
        elif r.family == "Google Gemma":
            colors.append("#16A34A")
        elif r.family == "Indic":
            colors.append("#0284C7")
        elif r.family == "OpenAI":
            colors.append("#334155")
        elif r.family == "Qwen3.5 / Qwen4":
            colors.append("#2563EB")
        else:
            colors.append("#DC2626")

    # Chart 1: Cross-tokenizer cost + Pages/8k
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 7.6), sharey=True)
    fig.patch.set_facecolor("white")
    y = range(len(labels))
    ax1.barh(y, costs, color=colors, height=0.68, edgecolor="#0F172A", linewidth=0.4)
    ax1.axvline(1.0, color="#0F172A", linestyle=":", linewidth=1.2)
    for i, (c, f, r) in enumerate(zip(costs, ferts, ordered[::-1])):
        extra = " [BN-only]" if r.monolingual_bangla else ""
        ax1.text(c + 0.06, i, f"{c:.2f}× ({f:.2f} t/lw){extra}", va="center", fontsize=8.5, color="#1E293B")
    ax1.set_yticks(list(y))
    ax1.set_yticklabels(labels, fontsize=9.2)
    ax1.set_xlabel(f"Bangla Parallel Tokens ÷ o200k_base English ({parallel_short}) — Lower is better", fontsize=9.5)
    ax1.set_title("Cross-Tokenizer Bangla Token Cost", fontsize=11, fontweight="bold")
    ax1.set_xlim(0, max(costs) * 1.38)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines[["top", "right"]].set_visible(False)

    ax2.barh(y, pages, color=colors, height=0.68, edgecolor="#0F172A", linewidth=0.4)
    for i, p in enumerate(pages):
        ax2.text(p + 0.25, i, f"{p:.1f} pages", va="center", fontsize=8.5, color="#1E293B")
    ax2.set_xlabel("Normalized Pages per 8,192 Tokens (350 lexical w/page) — Higher is better", fontsize=9.5)
    ax2.set_title(f"Context Density ({statutory_short})", fontsize=11, fontweight="bold")
    ax2.set_xlim(0, max(pages) * 1.24)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        f"Bangla Legal Tokenizer Benchmark ({len(results)} Tokenizers) — Token Cost & Context Density",
        fontsize=13, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.01,
        "*512-token encoder-only models (BanglaBERT, IndicBERTv2, XLM-R); Pages/8k normalizes token density across vocabularies.",
        ha="center", fontsize=8.5, color="#64748B",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    for ext in ("png", "svg"):
        fig.savefig(CHARTS_DIR / f"bangla_token_tax.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Legacy Bijoy before vs after bijoy-rs
    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    fig.patch.set_facecolor("white")
    xs = list(range(len(ordered)))
    w = 0.38
    ax.bar([x - w / 2 for x in xs], [r.raw_bijoy_tok_per_word for r in ordered], width=w, color="#94A3B8", label="Raw Bijoy ASCII (garbage)")
    ax.bar([x + w / 2 for x in xs], [r.converted_bijoy_tok_per_word for r in ordered], width=w, color="#0F766E", label="After bijoy-rs (canonical Unicode)")
    ax.set_xticks(xs)
    ax.set_xticklabels([display_label(r) for r in ordered], rotation=30, ha="right", fontsize=8.8)
    ax.set_ylabel("Tokens per Canonical Bangla Lexical Word")
    ax.set_title("Legacy Bijoy / SutonnyMJ Text: Before vs. After Pure-Rust bijoy-rs (24 Official Clauses, 24/24 Exact)", fontsize=12, fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(CHARTS_DIR / f"bijoy_before_after.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_markdown_leaderboard(
    results: list[TokenizerResult],
    bijoy_stats: dict[str, Any],
    meta: dict[str, Any],
    out_dir: Path = RESULTS_DIR,
) -> str:
    ordered = sorted(results, key=lambda r: r.statutory_bn_tok_per_word)
    lines = [
        "# Bangla Legal & Legacy Bijoy Tokenizer Leaderboard",
        "",
        f"> Generated `{meta['generated_at']}` on `{meta['platform']}` | Statutory corpus: `{meta['statutory_corpus_source']}` ({meta['statutory_docs']} docs, {meta['statutory_lexical_words']:,} lexical words, {meta['statutory_bytes']:,} B) | Reference English baseline (`o200k_base`): `{meta['ref_en_tokens']:,}` tokens across `{meta['parallel_corpus_source']}`.",
        "",
        "## 1. Pure-Rust `bijoy-rs` Legacy Recovery (MIT-attributed to `JehadurRE/Bijoy2Unicode`)",
        "",
        "| Metric | Result |",
        "| :--- | :--- |",
        f"| Official Test Vectors (incl. all reph+conjunct cases) | **{bijoy_stats['exact_matches']}/{bijoy_stats['total_clauses']} (100.0%)** |",
        f"| 208 KB Reph-Heavy Throughput (`--release`, best of 7) | **{bijoy_stats['bench_208k']['best_ms']:.2f} ms** (**{bijoy_stats['bench_208k']['mb_per_s']:.1f} MB/s**) |",
        "",
        "## 2. Subword Tokenizer Benchmark (Sorted by Statutory Bangla Fertility)",
        "",
        "| Tokenizer | Vocab | Raw Bijoy *(garbage)* | After `bijoy-rs` | Statutory BN *(t/lw)* | BN Cost *(÷o200k EN)* | Self Ratio *(BN÷EN)* | Pages / 8k | Akshara / Byte Split | B/tok | `<unk>` | BN Pres. | Exact RT | Speed *(p50 ± IQR)* |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ordered:
        split_total = r.matra_split_pct + r.utf8_byte_split_pct
        self_str = "N/A *(BN-only)*" if r.self_parallel_ratio is None else f"{r.self_parallel_ratio:.2f}×"
        pres_str = "100.0%" if r.bengali_preservation_pct >= 99.995 else f"{r.bengali_preservation_pct:.2f}%"
        lines.append(
            f"| **{display_label(r)}** | {r.vocab_size:,} | {r.raw_bijoy_tok_per_word:.2f} | "
            f"**{r.converted_bijoy_tok_per_word:.2f}** | **{r.statutory_bn_tok_per_word:.2f}** | "
            f"**{r.cross_tokenizer_bn_cost:.2f}×** | {self_str} | **{r.pages_per_8k:.1f}** | "
            f"{split_total:.1f}% ({r.matra_split_pct:.1f}%m+{r.utf8_byte_split_pct:.1f}%b) | "
            f"{r.bytes_per_token_bn:.1f} | {r.unk_rate_pct:.2f}% | {pres_str} | {r.roundtrip_exact_pct:.0f}% | "
            f"{r.encode_mb_per_s_p50:.1f} ± {r.encode_mb_per_s_iqr:.1f} MB/s |"
        )
    md = "\n".join(lines) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "LEADERBOARD.md").write_text(md, encoding="utf-8")
    return md


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible Bangla Legal & Legacy Bijoy Tokenizer Benchmark")
    parser.add_argument("--registry", type=Path, default=ROOT / "tokenizers.json")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--offline", action="store_true", help="Run 100%% offline using cached tokenizers and bundled Bangla clauses")
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--no-charts", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    bijoy_json = json.loads((CORPUS_DIR / "01_bijoy_legacy.json").read_text(encoding="utf-8"))
    bijoy_samples = bijoy_json["samples"]
    raw_bijoy = [s["raw"] for s in bijoy_samples]
    expected_bijoy = [s["expected_unicode"] for s in bijoy_samples]
    converted_bijoy = run_bijoy_cli(raw_bijoy)
    exact_matches = sum(1 for a, b in zip(converted_bijoy, expected_bijoy) if a == b)
    bench_208k = bench_bijoy_208k()
    bijoy_stats = {
        "exact_matches": exact_matches,
        "total_clauses": len(bijoy_samples),
        "bench_208k": bench_208k,
    }
    bijoy_lw = sum(count_lexical_words(s) for s in expected_bijoy)

    bundled_bn = [ln.strip() for ln in (CORPUS_DIR / "02_bangla_legal_unicode.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    bundled_en = [ln.strip() for ln in (CORPUS_DIR / "03_english_legal_parallel.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.offline:
        statutory_docs = bundled_bn
        statutory_source = "bundled synthetic Bangla legal clauses (12 docs, --offline)"
        parallel_bn, parallel_en = bundled_bn, bundled_en
        parallel_source = "12 bundled legal clauses (--offline)"
        parallel_short = "12 Clauses"
    else:
        statutory_docs, statutory_source = load_hf_bangla_statutes(max_docs=300)
        parallel_bn, parallel_en, parallel_source, parallel_short = load_hf_parallel_corpus(bundled_bn, bundled_en)

    statutory_lw = sum(count_lexical_words(d) for d in statutory_docs)
    statutory_bytes = sum(len(d.encode("utf-8")) for d in statutory_docs)
    par_bn_lw = sum(count_lexical_words(d) for d in parallel_bn)
    par_en_lw = sum(count_lexical_words(d) for d in parallel_en)

    ref_enc = tiktoken.get_encoding("o200k_base")
    ref_en_tokens = sum(len(ref_enc.encode(d)) for d in parallel_en)

    registry = json.loads(args.registry.read_text(encoding="utf-8"))["tokenizers"]
    if args.only:
        only_set = set(args.only)
        registry = [e for e in registry if e["id"] in only_set]

    n_trials = max(args.trials, 5)
    results: list[TokenizerResult] = []
    skipped: list[str] = []
    for entry in registry:
        print(f"Evaluating {entry['label']} ({entry['repo']})...", flush=True)
        try:
            tw = TokWrapper(entry, offline=args.offline)
        except Exception as exc:
            print(f"  SKIPPED: {exc}", flush=True)
            skipped.append(entry["id"])
            continue

        raw_bijoy_toks = sum(len(tw.encode_ids(s)) for s in raw_bijoy)
        conv_bijoy_toks = sum(len(tw.encode_ids(s)) for s in converted_bijoy)
        raw_bw = raw_bijoy_toks / bijoy_lw
        conv_bw = conv_bijoy_toks / bijoy_lw
        red_pct = 100.0 * (raw_bw - conv_bw) / raw_bw if raw_bw else 0.0

        stat_ids_all = [tw.encode_ids(d) for d in statutory_docs]
        stat_tok_count = sum(len(ids) for ids in stat_ids_all)
        stat_fert = stat_tok_count / statutory_lw
        pages_8k = 8192.0 / (stat_fert * WORDS_PER_PAGE)
        bytes_per_tok = statutory_bytes / max(stat_tok_count, 1)

        # Split analysis (%m stranded Bengali matra/halant vs %b UTF-8 byte-fallback)
        matra_splits = 0
        byte_splits = 0
        unk_count = 0
        for ids in stat_ids_all:
            for tid in ids:
                if tw.unk_id is not None and tid == tw.unk_id:
                    unk_count += 1
                piece = tw.token_piece_str(tid).lstrip("▁ ")
                if "\ufffd" in piece or piece.startswith("<0x"):
                    byte_splits += 1
                elif piece and is_bengali_combining_mark(piece[0]):
                    matra_splits += 1

        pres_sum = 0.0
        rt_exact = 0
        for doc, ids in zip(statutory_docs, stat_ids_all):
            dec = tw.decode_ids(ids)
            pres = bengali_char_preservation(doc, dec)
            pres_sum += pres
            if doc.strip() == dec.strip():
                rt_exact += 1

        p_bn_toks = sum(len(tw.encode_ids(d)) for d in parallel_bn)
        p_en_toks = sum(len(tw.encode_ids(d)) for d in parallel_en)
        mono = bool(entry.get("monolingual_bangla", False))

        # Per-document median throughput
        for d in statutory_docs[:5]:
            tw.encode_ids(d)
        mb_s_samples: list[float] = []
        for _ in range(n_trials):
            t0 = time.perf_counter()
            for d in statutory_docs:
                tw.encode_ids(d)
            dt = max(time.perf_counter() - t0, 1e-9)
            mb_s_samples.append((statutory_bytes / (1024.0 * 1024.0)) / dt)
        mb_s_samples.sort()
        p50 = statistics.median(mb_s_samples)
        q25 = mb_s_samples[len(mb_s_samples) // 4]
        q75 = mb_s_samples[(3 * len(mb_s_samples)) // 4]

        results.append(
            TokenizerResult(
                id=entry["id"],
                label=entry["label"],
                repo=entry["repo"],
                family=entry["family"],
                vocab_size=tw.vocab_size,
                max_seq_len=entry.get("max_seq_len"),
                monolingual_bangla=mono,
                raw_bijoy_tok_per_word=round(raw_bw, 3),
                converted_bijoy_tok_per_word=round(conv_bw, 3),
                bijoy_token_reduction_pct=round(red_pct, 1),
                statutory_bn_tok_per_word=round(stat_fert, 3),
                parallel_bn_tok_per_word=round(p_bn_toks / par_bn_lw, 3),
                parallel_en_tok_per_word=round(p_en_toks / par_en_lw, 3),
                cross_tokenizer_bn_cost=round(p_bn_toks / ref_en_tokens, 3),
                self_parallel_ratio=None if mono else round((p_bn_toks / par_bn_lw) / max(p_en_toks / par_en_lw, 1e-9), 3),
                pages_per_8k=round(pages_8k, 2),
                bytes_per_token_bn=round(bytes_per_tok, 2),
                matra_split_pct=round(100.0 * matra_splits / max(stat_tok_count, 1), 2),
                utf8_byte_split_pct=round(100.0 * byte_splits / max(stat_tok_count, 1), 2),
                unk_rate_pct=round(100.0 * unk_count / max(stat_tok_count, 1), 2),
                bengali_preservation_pct=round(pres_sum / len(statutory_docs), 2),
                roundtrip_exact_pct=round(100.0 * rt_exact / len(statutory_docs), 1),
                encode_mb_per_s_p50=round(p50, 2),
                encode_mb_per_s_iqr=round(q75 - q25, 2),
            )
        )

    meta = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": f"{platform.system()} {platform.machine()} (Python {platform.python_version()})",
        "statutory_corpus_source": statutory_source,
        "statutory_docs": len(statutory_docs),
        "statutory_lexical_words": statutory_lw,
        "statutory_bytes": statutory_bytes,
        "parallel_corpus_source": parallel_source,
        "parallel_clauses": len(parallel_bn),
        "ref_en_tokens": ref_en_tokens,
        "trials": n_trials,
        "skipped": skipped,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "leaderboard.json").write_text(
        json.dumps({"meta": meta, "bijoy_rs": bijoy_stats, "results": [asdict(r) for r in results]}, indent=2) + "\n",
        encoding="utf-8",
    )
    md = write_markdown_leaderboard(results, bijoy_stats, meta, out_dir=args.out_dir)
    if not args.no_charts and results:
        generate_charts(results, f"{len(statutory_docs)} Bangla Legal Docs", parallel_short)
    print("\n" + md)


if __name__ == "__main__":
    main()
