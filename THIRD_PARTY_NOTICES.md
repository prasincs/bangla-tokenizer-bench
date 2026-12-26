# Third-Party Notices

This repository is dual-licensed under **MIT OR Apache-2.0**.

## `crates/bijoy-rs`

The pure-Rust Bijoy / SutonnyMJ → Bengali Unicode mapping tables, reph/kar
reordering algorithm, detection helpers, and test vectors in `crates/bijoy-rs`
and `corpus/01_bijoy_legacy.json` are ported from:

- **JehadurRE/Bijoy2Unicode** — https://github.com/JehadurRE/Bijoy2Unicode
- **Copyright (c) 2026 Md. Jehadur Rahman Emran**
- **License:** MIT License

```text
MIT License

Copyright (c) 2026 Md. Jehadur Rahman Emran

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Datasets & Tokenizers

- **`momahadi/bangladesh-legal-qa-dataset`** (CC-BY-4.0)
- **`Helsinki-NLP/opus-100`** (`en-bn` test split)
- **Gemma 4 / Gemma 3 / Llama 3.2** tokenizers loaded from ungated `unsloth/` Hugging Face mirrors, pinned by 40-char commit SHA.
- **`konko/bengali-bpe-tokenizer`** and **`konko/bornomala-bengali-tokenizer`** (Apache-2.0).
- **`md-nishat-008/TigerLLM-1B-it`** (CC-BY-4.0).
