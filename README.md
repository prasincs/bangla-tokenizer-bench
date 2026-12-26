# `bangla-tokenizer-bench`

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

An open, reproducible benchmark of **15 revision-pinned Bangla, Indic, and frontier multilingual LLM tokenizers** across **300 real Bangladeshi statutory sections** ([`sakhadib/Bangladesh-Legal-Acts-Dataset`](https://huggingface.co/datasets/sakhadib/Bangladesh-Legal-Acts-Dataset), CC-BY-4.0, 23,539 lexical words / 453 KB), **212 unique parallel Bangla↔English pairs** (12 legal clauses + 200 deduplicated [`Helsinki-NLP/opus-100`](https://huggingface.co/datasets/Helsinki-NLP/opus-100) `bn-en` test pairs, `3,908` `o200k_base` English reference tokens), and **24 legacy Bijoy / SutonnyMJ clauses** (including all reph+conjunct cases) recovered by pure-Rust **`bijoy-rs`** (MIT-attributed to [`JehadurRE/Bijoy2Unicode`](https://github.com/JehadurRE/Bijoy2Unicode)).

> *Preeti (Nepali) and Bijoy (Bangla) are cousins:* sibling repo to [`prasincs/nepali-tokenizer-bench`](https://github.com/prasincs/nepali-tokenizer-bench) and [`prasincs/akshar`](https://github.com/prasincs/akshar).

---

## Headline Findings

1. **Pure-Rust `bijoy-rs` hits 24/24 (100.0%) exact parity on `JehadurRE/Bijoy2Unicode` test vectors at `38.8 MB/s`:**
   * `#![forbid(unsafe_code)]`, linear-time reph/kar reordering, intentionally preserves precomposed nukta forms (`ড়` `U+09DC`, `ঢ়` `U+09DD`, `য়` `U+09DF`) that Unicode NFC would decompose.
   * Converts **208 KB** of reph-heavy Bijoy text (`Kg©KZ©vi ch©šÍ Kvh©µg me©¯Í‡i ...`) in **`5.11 ms` (`38.8 MB/s`)** on Darwin arm64 (`--release`).
2. **Up to `5.33×` vs. English (`5.90×` best-to-worst spread) — worse than Nepali on `Llama 3.2` and GPT-4 `cl100k_base`:**
   * **`OpenAI cl100k_base` (GPT-4)** spends **8.73 tok/lexical word** (`5.33×`, **91.9%** fragmented/byte-fallback tokens, only **2.7** pages/8k), and **`Llama 3.2 (128k)`** spends **8.69 t/lw** (`5.29×`, **91.4%** splits, **2.7** pages/8k).
   * **`TituLM-3B` (Llama 3.2 Bangla)** cuts `Llama 3.2`'s Bangla cost by **4.1×** to **2.10 t/lw** (`1.26×`, **11.1** pages/8k, `100%` exact RT).
   * **`Gemma 4 (262k)`**, **`Gemma 3 (262k)`**, and **`TigerLLM-1B` (Gemma 3)** tie at **1.80 t/lw** (`1.17×`, **13.0** pages/8k, `100%` exact RT, `0.00% <unk>`).
   * **`OpenAI o200k_base` (GPT-4o / o3)** slashes GPT-4's cost **3.3×** to **2.64 t/lw** (`1.61×`, **8.9** pages/8k) at **40.4 MB/s**.
3. **Real Unicode & vocabulary bugs surfaced across published Bangla/multilingual tokenizers:**
   * **`Qwen3.5-0.8B` (248k, shared with `Qwen4`) & `XLM-RoBERTa-base*` (`8%` exact RT, `98.5%` BN pres):** NFC normalization decomposes Bengali's precomposed `য়`/`ড়`/`ঢ়` (`U+09DF`/`U+09DC`/`U+09DD`) into base + nukta, breaking exact string round-trips.
   * **`BanglaBERT (BUET)*` (`6.35% <unk>`, `88.10%` BN pres):** Drops out-of-vocabulary legal characters to `[UNK]`.
   * **`Konko Bengali BPE` & `Konko Bornomala` (`0.00%` BN pres, `7.24 t/lw`):** Published HF repos emit whitespace-only decoded output on Bengali text.

![Bangla Token Cost and Context Density](charts/bangla_token_tax.png)

![Legacy Bijoy Before vs After bijoy-rs](charts/bijoy_before_after.png)

---

## Full Leaderboard (15 Tokenizers, 300 Real Bangladeshi Legal Sections)

See [`results/LEADERBOARD.md`](results/LEADERBOARD.md) and [`results/leaderboard.json`](results/leaderboard.json) for full machine-readable output.

| Tokenizer | Vocab | Raw Bijoy *(garbage)* | After `bijoy-rs` | Statutory BN *(t/lw)* | BN Cost *(÷o200k EN)* | Self Ratio *(BN÷EN)* | Pages / 8k | Akshara / Byte Split | B/tok | `<unk>` | BN Pres. | Exact RT | Speed *(p50)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BanglaBERT (BUET)*** | 32,000 | 3.32 | **1.43** | **1.48** | **0.97×** | N/A *(BN-only)* | **15.8** | 0.0% (0.0%m+0.0%b) | 13.0 | 6.35% | 88.10% | 0% | 15.0 MB/s |
| **IndicBERTv2 (AI4Bharat)*** | 250,000 | 5.43 | **1.57** | **1.56** | **0.99×** | 1.11× | **15.0** | 0.0% (0.0%m+0.0%b) | 12.3 | 0.00% | 100.0% | 0% | 21.1 MB/s |
| **TigerLLM-1B (Gemma 3)** | 262,145 | 4.75 | **2.21** | **1.80** | **1.17×** | 1.29× | **13.0** | 10.6% (10.6%m+0.0%b) | 10.7 | 0.00% | 100.0% | 100% | 14.5 MB/s |
| **Gemma 4 (262k)** | 262,144 | 4.75 | **2.21** | **1.80** | **1.17×** | 1.29× | **13.0** | 10.6% (10.6%m+0.0%b) | 10.7 | 0.00% | 100.0% | 100% | 14.6 MB/s |
| **Gemma 3 (262k)** | 262,145 | 4.75 | **2.21** | **1.80** | **1.17×** | 1.29× | **13.0** | 10.6% (10.6%m+0.0%b) | 10.7 | 0.00% | 100.0% | 100% | 13.9 MB/s |
| **TituLM-3B (Llama 3.2)** | 170,497 | 5.11 | **2.57** | **2.10** | **1.26×** | 1.41× | **11.1** | 38.5% (4.5%m+34.0%b) | 9.2 | 0.00% | 100.0% | 100% | 12.5 MB/s |
| **XLM-RoBERTa-base*** | 250,002 | 5.36 | **2.18** | **2.47** | **1.48×** | 1.48× | **9.5** | 12.5% (12.5%m+0.0%b) | 7.8 | 0.03% | 98.56% | 8% | 12.8 MB/s |
| **Sarvam-1 (68k Indic)** | 68,096 | 7.82 | **2.71** | **2.58** | **1.51×** | 1.45× | **9.1** | 26.3% (14.6%m+11.7%b) | 7.5 | 0.00% | 100.0% | 100% | 14.7 MB/s |
| **OpenAI o200k_base (GPT-4o)** | 200,019 | 4.82 | **3.46** | **2.64** | **1.61×** | 1.83× | **8.9** | 29.9% (29.1%m+0.8%b) | 7.3 | 0.00% | 100.0% | 100% | 40.4 MB/s |
| **DeepSeek-V3 / R1** | 128,815 | 4.96 | **4.04** | **3.11** | **1.94×** | 2.17× | **7.5** | 37.1% (33.4%m+3.7%b) | 6.2 | 0.00% | 100.0% | 100% | 11.4 MB/s |
| **Qwen3.5-0.8B (248k)** | 248,077 | 5.18 | **4.36** | **3.50** | **2.08×** | 2.31× | **6.7** | 31.0% (26.6%m+4.4%b) | 5.5 | 0.00% | 98.52% | 8% | 11.7 MB/s |
| **Konko Bengali BPE** | 64,000 | 7.25 | **8.86** | **7.24** | **4.42×** | N/A *(BN-only)* | **3.2** | 0.0% (0.0%m+0.0%b) | 2.7 | 0.00% | 0.00% | 0% | 15.7 MB/s |
| **Konko Bornomala** | 64,000 | 7.25 | **8.86** | **7.24** | **4.42×** | N/A *(BN-only)* | **3.2** | 0.0% (0.0%m+0.0%b) | 2.7 | 0.00% | 0.00% | 0% | 16.0 MB/s |
| **Llama 3.2 (128k)** | 128,256 | 5.07 | **10.14** | **8.69** | **5.29×** | 5.89× | **2.7** | 91.4% (6.6%m+84.9%b) | 2.2 | 0.00% | 100.0% | 100% | 7.8 MB/s |
| **OpenAI cl100k_base (GPT-4)** | 100,277 | 5.25 | **10.14** | **8.73** | **5.33×** | 5.93× | **2.7** | 91.9% (6.5%m+85.3%b) | 2.2 | 0.00% | 100.0% | 100% | 27.6 MB/s |

\* `512`-token encoder-only models; `Pages / 8k` normalizes token density at `350` lexical words/page across all vocabularies.

---

## Reproduce Locally

```bash
cargo test --release && cargo build --release
uv run bench.py
# Or offline smoke test:
uv run bench.py --offline --only openai-o200k --trials 5 --no-charts --out-dir /tmp/smoke
```

## Attribution & Licenses

* Code & bundled synthetic fixtures: dual-licensed `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`).
* **`crates/bijoy-rs`** & `corpus/01_bijoy_legacy.json`: ported from [`JehadurRE/Bijoy2Unicode`](https://github.com/JehadurRE/Bijoy2Unicode) (`Copyright (c) 2026 Md. Jehadur Rahman Emran`, **MIT License**). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
* Datasets: `sakhadib/Bangladesh-Legal-Acts-Dataset` (CC-BY-4.0), `Helsinki-NLP/opus-100` (`bn-en`).
* Gemma 4 / Gemma 3 / Llama 3.2 tokenizers loaded from ungated `unsloth/` Hugging Face mirrors pinned by 40-char commit SHA.
