# `nepali-tokenizer-bench`

[![Colab: Run Benchmark](https://img.shields.io/badge/Colab-Run%20Benchmark-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/prasincs/nepali-tokenizer-bench/blob/main/colab/nepali_tokenizer_benchmark.ipynb)
[![Colab: Try akshar + Fine-Tune](https://img.shields.io/badge/Colab-Try%20akshar%20%2B%20Fine--Tune-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/prasincs/nepali-tokenizer-bench/blob/main/colab/try_akshar_and_finetune.ipynb)
[![Colab: Nepal Bar Exam Pilot](https://img.shields.io/badge/Colab-Nepal%20Bar%20Exam%20Pilot-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/prasincs/nepali-tokenizer-bench/blob/main/colab/nepal_bar_exam_pilot.ipynb)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

An open, reproducible, zero-Rust benchmark of **17 revision-pinned Nepali, Indic, and frontier multilingual LLM tokenizers** across **355 grounded synthetic Nepali legal QA docs** (`chhatramani/nepal-legal-qa-benchmark_v1`, CC-BY-4.0, generated from 9 Nepali statutes, Markdown-stripped), **214 unique parallel Nepali↔English pairs** (16 literal legal clauses + 198 deduplicated `Helsinki-NLP/opus-100` `en-ne` test pairs, `2,788` English tokens), **18 multi-font legacy TTF/PUA legal clauses** (*Preeti*, *Fontasy Himali TT*, *PCS NEPALI*, and *PUA `U+F0xx`*), code-mixed legal citations, and Romanized Nepali — powered upstream by [**`akshar`**](https://github.com/prasincs/akshar) `v0.82.0`.

> **Want your tokenizer on the leaderboard?** Add one entry to [`tokenizers.json`](tokenizers.json), run `bench.py`, and open a PR — see [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## Headline Findings

1. **Up to 5.34× Nepali Token Cost on legacy byte-level BPEs — and big wins in Gemma 3, o200k, Sarvam-1, and Qwen3.5:**
   * **`OpenAI cl100k_base` (GPT-4)** spends **6.89 tok/lexical word** (`5.34×` vs. `o200k` English ref across 214 unique parallel pairs, **78.0%** fragmented tokens, **3.4** pages/8k). **`Qwen2.5-0.5B`** & **`Qwen3-1.7B`** spend **6.44 t/lw** (`4.96×`, **69.4%** splits, **3.6** pages/8k).
   * Among **drop-in open LLMs (zero CPT / no embedding resize)**, **`Gemma 4 (262k)`** & **`Gemma 3 (262k)`** tie for the lead at **2.13 t/lw** (`1.64×`, **11.0** pages/8k, only **8.0%** splits — Gemma 4 keeps the exact same 262k SentencePiece Nepali tokenization as Gemma 3, vocab `262,144` vs `262,145`), followed by **`Sarvam-1 (68k Indic)`** (**2.43 t/lw**, `1.97×`, **9.6** pages/8k) and **`Qwen3.5-0.8B (248k)`** (**3.30 t/lw**, `2.56×`, **7.1** pages/8k — cutting Qwen3/2.5's tax nearly in half and outperforming `Qwen3-Nepali (sidskarki)` `2.79×`, `Llama 3.2` `2.88×`, and `DeepSeek-V3` `3.41×` on parallel pairs).
   * Among closed/API tokenizers, **`OpenAI o200k_base` (GPT-4o / o3)** drops GPT-4's cost **~3×** to **2.28 t/lw** (`1.81×`, **10.3** pages/8k) at **45.3 MB/s**.
2. **HimalayaAI's SentencePiece BPEs top the leaderboard — and our audit uncovered a real `character_coverage` bug in them:**
   * **`HimalayaAI BPE-128k / 100k / 64k`** reach **1.40–1.47 t/lw** (`1.06×–1.15×` parity with English, **16.0–16.7** normalized pages/8k — **4.6×** denser than Qwen3/2.5), **23.6–25.2 MB/s** per-doc CPU speed, and **100%** exact round-trip.
   * **Bug caught:** HimalayaAI's SentencePiece vocabulary is missing rare Devanagari codepoints (`ऐ`, `ऊ`, `ऋ`, `ः`, `॥`, `U+200D`) — likely from `character_coverage < 1.0` — causing **2.1–2.2%** UTF-8 byte-fallback tokens where everyday legal words like **`ऐन`** (*Act/Statute*) split into 5 tokens (`['▁', '<0xE0>', '<0xA4>', '<0x90>', 'न']`).
3. **Three round-trip bugs exposed automatically by `akshar`'s pure-Rust `classify_akshara_errors` taxonomy (plus pre-tokenizer matra splitting):**
   * **`NepBERTa*` (`41,628` edits: `17,155` `matra_order` + `13,337` `conjunct_halant` + `7,474` `reph_r` + `2,043` `nukta_bindu`; `83.47%` Dev char preservation):** Its `vocab.txt` actually contains 27k+ matra-intact tokens (including `नेपाल`), **but the HF repo omits `tokenizer_config.json`**, causing `AutoTokenizer.from_pretrained("NepBERTa/NepBERTa")` to fall back to `BertTokenizer(do_lower_case=True, strip_accents=None)` (which follows `do_lower_case=True`) — deleting **96%+** of its edits as genuine Devanagari combining marks (`नेपाल` → `नपाल`, `निर्णय` → `निरणय`, `हुनेछ` → `हनछ`). Pass `strip_accents=False` as a workaround.
   * **`XLM-RoBERTa-base*` (`65/65` `whitespace_split`; `99.97%` Dev+ZWJ pres.; `85%` exact RT):** Replaces mandatory Nepali `U+200D` (ZWJ in eyelash-ra verbs like `पुर्‍याउने`) with an ASCII space (`पुर् याउने`).
   * **`IndicBERTv2*` (`41,307` edits: `26,560` `#` `latin_mistranscode` + `14,607` `whitespace_split`, `0` Devanagari matra/halant edits):** `100.0%` Devanagari character preservation, but `tokenizer.json` has `"decoder": null`, leaving raw WordPiece `##` prefixes & `/` spacing on decoded subwords (`२० ##८ ##१`).
   * *Pre-tokenization split (0 round-trip edits):* **`Llama 3.2`** strands **`52.9%`** of Devanagari matras because its `\p{L}+` pre-tokenizer excludes `\p{M}`, gluing every matra onto the *next* consonant (`नेपाल` → `'न'`, `'ेप'`, `'ाल'`).
4. **Legacy Nepali government PDFs break every tokenizer without `akshar`:**
   * Pure-Rust **`akshar` `v0.82.0`** auto-detects **18/18 (100.0%)** clauses across *Preeti*, *Fontasy Himali TT*, *PCS NEPALI*, and *PUA `U+F0xx`* — eliminating **`1,027` raw akshara edits (dominant: `latin_mistranscode`, `770`) → `0` edits** and dropping HimalayaAI BPE-128k from **5.09 garbage ASCII tokens/word → 1.35 canonical Nepali tokens/word (−73.4%)**.

![Nepali Token Cost and Context Density](charts/nepali_token_tax.png)

![Legacy TTF Before vs After akshar](charts/akshar_before_after.png)

![Devanagari Pre-Tokenization Ceiling and Per-Doc Throughput](charts/akshara_split_and_speed.png)

---

## Full Leaderboard (17 Tokenizers, 355 Grounded Nepali Legal QA Docs)

See [`results/LEADERBOARD.md`](results/LEADERBOARD.md) and [`results/leaderboard.json`](results/leaderboard.json) for full machine-readable output (including IQR, `<unk>`, and `akshar` stage timings).

| Tokenizer | Vocab | Raw TTF *(garbage)* | After `akshar` | Statutory NP *(t/lw)* | Mixed NP+EN | Romanized *(raw → IME)* | NP Cost *(÷o200k EN)* | Self Ratio *(NP÷EN)* | Pages / 8k | Akshara / Byte Split | B/tok | Dev+ZWJ Pres. | Akshara RT Edits *(akshar classifier)* | Per-Doc Speed *(p50)* |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **HimalayaAI BPE-128k** | 128,000 | 5.09 | **1.35** | **1.40** | 1.97 | 1.76 → 1.51 | **1.06×** | 1.06× | **16.7** | 3.0% (0.8%m+2.2%b) | 12.7 | 100.0% | 0 *(clean)* | 23.6 MB/s |
| **HimalayaAI BPE-100k** | 100,000 | 5.17 | **1.38** | **1.42** | 2.04 | 1.82 → 1.54 | **1.08×** | 1.07× | **16.5** | 3.1% (1.0%m+2.1%b) | 12.6 | 100.0% | 0 *(clean)* | 23.6 MB/s |
| **HimalayaAI BPE-64k** | 64,000 | 5.27 | **1.41** | **1.47** | 2.13 | 1.93 → 1.56 | **1.15×** | 1.11× | **16.0** | 3.4% (1.4%m+2.1%b) | 12.2 | 100.0% | 0 *(clean)* | 25.2 MB/s |
| **IndicBERTv2 (AI4Bharat)*** | 250,000 | 4.80 | **1.42** | **1.47** | 1.89 | 2.11 → 1.62 | **1.22×** | 1.17× | **15.9** | 4.6% (4.6%m+0.0%b) | 12.1 | 100.0% | **41,307** (`latin_mistranscode`) | 22.4 MB/s |
| **XLM-RoBERTa-base*** | 250,002 | 4.82 | **1.64** | **1.71** | 2.04 | 2.45 → 1.85 | **1.42×** | 1.24× | **13.7** | 6.8% (6.8%m+0.0%b) | 10.4 | 99.97% | **65** (`whitespace_split`) | 14.3 MB/s |
| **Gemma 4 (262k)** | 262,144 | 4.45 | **2.09** | **2.13** | 2.54 | 2.63 → 2.17 | **1.64×** | 1.62× | **11.0** | 8.0% (8.0%m+0.0%b) | 8.3 | 100.0% | 0 *(clean)* | 15.3 MB/s |
| **Gemma 3 (262k)** | 262,145 | 4.45 | **2.09** | **2.13** | 2.54 | 2.63 → 2.17 | **1.64×** | 1.62× | **11.0** | 8.0% (8.0%m+0.0%b) | 8.3 | 100.0% | 0 *(clean)* | 16.9 MB/s |
| **NepBERTa*** | 30,523 | 4.84 | **2.05** | **2.16** | 3.39 | 4.43 → 1.98 | **1.68×** | N/A *(NP-only)* | **10.8** | 5.0% (5.0%m+0.0%b) | 8.2 | 83.47% | **41,628** (`matra_order`) | 11.6 MB/s |
| **OpenAI o200k_base (GPT-4o)** | 200,019 | 4.45 | **2.28** | **2.28** | 2.50 | 2.63 → 2.23 | **1.81×** | 1.81× | **10.3** | 23.5% (22.8%m+0.7%b) | 7.8 | 100.0% | 0 *(clean)* | 45.3 MB/s |
| **Sarvam-1 (68k Indic)** | 68,096 | 5.41 | **2.21** | **2.43** | 2.90 | 3.66 → 2.29 | **1.97×** | 1.69× | **9.6** | 9.4% (9.0%m+0.4%b) | 7.3 | 100.0% | 0 *(clean)* | 18.0 MB/s |
| **Qwen3-Nepali (sidskarki)** | 166,925 | 4.74 | **2.88** | **3.09** | 2.97 | 3.01 → 3.81 | **2.79×** | 2.76× | **7.6** | 38.0% (7.4%m+30.6%b) | 5.8 | 100.0% | 0 *(clean)* | 11.2 MB/s |
| **Qwen3.5-0.8B (248k)** | 248,077 | 4.72 | **3.39** | **3.30** | 3.44 | 2.79 → 3.20 | **2.56×** | 2.54× | **7.1** | 23.2% (16.5%m+6.7%b) | 5.4 | 100.0% | 0 *(clean)* | 11.4 MB/s |
| **Llama 3.2 (128k)** | 128,256 | 4.69 | **3.69** | **3.70** | 3.29 | 2.85 → 3.30 | **2.88×** | 2.88× | **6.3** | 54.2% (52.9%m+1.4%b) | 4.8 | 100.0% | 0 *(clean)* | 9.7 MB/s |
| **DeepSeek-V3 / R1** | 128,815 | 4.73 | **4.21** | **4.16** | 3.50 | 2.84 → 3.70 | **3.41×** | 3.35× | **5.6** | 44.0% (33.7%m+10.2%b) | 4.3 | 100.0% | 0 *(clean)* | 11.6 MB/s |
| **Qwen3-1.7B** | 151,669 | 4.74 | **6.57** | **6.44** | 5.15 | 3.01 → 5.83 | **4.96×** | 4.90× | **3.6** | 69.4% (12.3%m+57.0%b) | 2.8 | 100.0% | 0 *(clean)* | 8.0 MB/s |
| **Qwen2.5-0.5B** | 151,665 | 4.74 | **6.57** | **6.44** | 5.15 | 3.01 → 5.83 | **4.96×** | 4.90× | **3.6** | 69.4% (12.3%m+57.0%b) | 2.8 | 100.0% | 0 *(clean)* | 8.2 MB/s |
| **OpenAI cl100k_base (GPT-4)** | 100,277 | 4.75 | **6.98** | **6.89** | 5.22 | 2.91 → 6.10 | **5.34×** | 5.33× | **3.4** | 78.0% (11.5%m+66.4%b) | 2.6 | 100.0% | 0 *(clean)* | 27.2 MB/s |

\* `512`-token encoder-only models (`IndicBERTv2`, `XLM-RoBERTa-base`, `NepBERTa`); native limit is ~0.7–1.0 pages, while `Pages / 8k` normalizes token density at `350` lexical words/page across all vocabularies.

---

## Reproduce Locally in ~40 Seconds (Zero Rust)

Requires only [`uv`](https://docs.astral.sh/uv/) (Python 3.11+, Linux `x86_64`/`aarch64` or macOS `arm64`):

```bash
git clone https://github.com/prasincs/nepali-tokenizer-bench.git
cd nepali-tokenizer-bench

curl -fsSL https://github.com/prasincs/akshar/releases/download/v0.82.0/pip-links.html -o /tmp/akshar-links.html
uv run --find-links /tmp/akshar-links.html --with "akshar-native==0.82.0" --with "akshar-sdk==0.82.0" bench.py
# Or 100% offline once cached:
uv run --find-links /tmp/akshar-links.html --with "akshar-native==0.82.0" --with "akshar-sdk==0.82.0" bench.py --offline
```

## Benchmark Slices (`corpus/` + Open HF Dataset)

All bundled fixtures are synthetic / public-domain legal phrasing (zero PII):

1. `01_legacy_ttf_legal.json` — 18 multi-font legacy clauses (*Preeti*, *Fontasy Himali TT*, *PCS NEPALI*, and *PUA `U+F0xx`*).
2. Grounded Nepali Legal QA (`chhatramani/nepal-legal-qa-benchmark_v1`, `test` split, 355 docs, 43,739 lexical words, CC-BY-4.0, generated from 9 Nepali statutes, Markdown-stripped).
3. `02_statutory_nepali_unicode.txt` ↔ `05_english_legal_parallel.txt` + 198 unique `Helsinki-NLP/opus-100` (`en-ne`, `test` split) pairs — **214** deduplicated sentence-aligned parallel pairs (`2,788` `o200k_base` EN tokens) for computing monotonic Cross-Tokenizer Nepali Cost (`NP(t) ÷ o200k EN`) and within-model bilingual parity.
4. `03_code_mixed_legal_en_bs.txt` — Mixed Nepali + English legal citations (`Writ No. 079-WO-1024`, `CAR >= 8.50%`, `UNCITRAL`, BS dates).
5. `04_romanized_nepali.txt` — Romanized Nepali legal queries (evaluated raw vs. `akshar` Romanized IME).

## Attribution & Licenses

* Benchmark code & bundled synthetic fixtures: dual-licensed `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`).
* **`chhatramani/nepal-legal-qa-benchmark_v1`** (CC-BY-4.0): synthetic-but-grounded Nepali legal QA pairs generated from 9 Nepali statutes.
* **`Helsinki-NLP/opus-100`** (`en-ne`, `test` split): parallel Nepali↔English corpus.
* **Gemma 4 / Gemma 3 / Llama 3.2** tokenizers: loaded from ungated `unsloth/` Hugging Face mirrors (`unsloth/gemma-4-E2B-it`, `unsloth/gemma-3-1b-it`, `unsloth/Llama-3.2-1B-Instruct`), pinned by 40-char commit SHA.

## Related Projects

* **[`akshar`](https://github.com/prasincs/akshar)** — 100% Pure-Rust Nepali PDF & Image Converter, Legacy TTF Transcoder, `varnavinyas` Grammar Linter, and Zero-HTTP Python/Wasm SDK.
* **[Himalaya AI Labs](https://huggingface.co/himalaya-ai)** — Nepali SentencePiece BPE tokenizers, `HimalayaGPT`, and `nepalpixel-vlm-bench`.
* **[`chhatramani` Nepali Legal Benchmarks](https://huggingface.co/chhatramani)** — `nepal-legal-benchmark-20task` and `nepal-legal-qa-benchmark_v1`.
