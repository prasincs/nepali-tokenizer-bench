# Nepali Legal & Mixed-Script Tokenizer Leaderboard

> Generated `2026-12-25T19:47:29Z` on `Darwin arm64 (Python 3.12.15)` using `akshar-native` `0.82.0` | Statutory corpus: `chhatramani/nepal-legal-qa-benchmark_v1@fe5c3a9 (test, Nepali, 355 docs, Markdown-stripped)` (355 docs, 43,739 lexical words, 779,167 B) | Reference English parallel baseline (`o200k_base`): `2,788` tokens across `16 literal legal clauses + 198 unique OPUS-100 en-ne test pairs (Helsinki-NLP/opus-100@805090d)`.

## 1. Upstream Pure-Rust `akshar` Pre-Tokenizer (Auto-Detect Font, Median over Trials)

| Stage | Input Size | Median Latency | Throughput / Result |
| :--- | ---: | ---: | :--- |
| Multi-Font Auto-Detect Accuracy (Preeti + Himali + PCS + PUA) | 18 clauses | — | **18/18 (100.0%)** |
| Auto-Detect + Transcode Legacy TTF (all 18 clauses) | 1,236 B | **0.57 ms** | **2.18 MB/s** (`~0.031 ms`/clause) |
| Romanized Nepali IME (all 8 clauses) | 784 B | **0.01 ms** | **57.89 MB/s** |
| Unicode Confidence Lint (all 355 statutory docs) | 779,167 B | **1.90 ms** | **411.0 MB/s** (`score = 1.000`) |
| `varnavinyas` Editorial Grammar Check (16 literal legal clauses) | 3,704 B | **0.05 ms** | **68.4 MB/s** (`0` notes) |
| `classify_akshara_errors` vs. Independent Ground Truth | 18 clauses | — | **1,027 raw edits** (dominant: `latin_mistranscode`, 770) → **0 edits** after `akshar` |

## 2. Subword Tokenizer Benchmark (Sorted by Real Statutory Nepali Fertility)

| Tokenizer | Vocab | Raw TTF *(garbage)* | After `akshar` | Statutory NP *(t/lw)* | Mixed NP+EN | Romanized *(raw → IME)* | NP Cost *(÷o200k EN)* | Self Ratio *(NP÷EN)* | Pages / 8k | Akshara / Byte Split | B/tok | `<unk>` | Dev+ZWJ Pres. | Exact RT | Akshara RT Edits *(akshar classifier)* | Per-Doc Speed *(p50 ± IQR)* |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **HimalayaAI BPE-128k** | 128,000 | 5.09 | **1.35** | **1.40** | 1.97 | 1.76 → 1.51 | **1.06×** | 1.06× | **16.7** | 3.0% (0.8%m+2.2%b) | 12.7 | 0.00% | 100.0% | 100% | 0 *(clean)* | 23.6 ± 1.0 MB/s |
| **HimalayaAI BPE-100k** | 100,000 | 5.17 | **1.38** | **1.42** | 2.04 | 1.82 → 1.54 | **1.08×** | 1.07× | **16.5** | 3.1% (1.0%m+2.1%b) | 12.6 | 0.00% | 100.0% | 100% | 0 *(clean)* | 23.6 ± 0.2 MB/s |
| **HimalayaAI BPE-64k** | 64,000 | 5.27 | **1.41** | **1.47** | 2.13 | 1.93 → 1.56 | **1.15×** | 1.11× | **16.0** | 3.4% (1.4%m+2.1%b) | 12.2 | 0.00% | 100.0% | 100% | 0 *(clean)* | 25.2 ± 0.4 MB/s |
| **IndicBERTv2 (AI4Bharat)*** | 250,000 | 4.80 | **1.42** | **1.47** | 1.89 | 2.11 → 1.62 | **1.22×** | 1.17× | **15.9** | 4.6% (4.6%m+0.0%b) | 12.1 | 0.00% | 100.0% | 0% | **41,307** (`latin_mistranscode`) | 22.4 ± 0.2 MB/s |
| **XLM-RoBERTa-base*** | 250,002 | 4.82 | **1.64** | **1.71** | 2.04 | 2.45 → 1.85 | **1.42×** | 1.24× | **13.7** | 6.8% (6.8%m+0.0%b) | 10.4 | 0.00% | 99.97% | 85% | **65** (`whitespace_split`) | 14.3 ± 0.1 MB/s |
| **Gemma 4 (262k)** | 262,144 | 4.45 | **2.09** | **2.13** | 2.54 | 2.63 → 2.17 | **1.64×** | 1.62× | **11.0** | 8.0% (8.0%m+0.0%b) | 8.3 | 0.00% | 100.0% | 100% | 0 *(clean)* | 15.3 ± 0.1 MB/s |
| **Gemma 3 (262k)** | 262,145 | 4.45 | **2.09** | **2.13** | 2.54 | 2.63 → 2.17 | **1.64×** | 1.62× | **11.0** | 8.0% (8.0%m+0.0%b) | 8.3 | 0.00% | 100.0% | 100% | 0 *(clean)* | 16.9 ± 0.1 MB/s |
| **NepBERTa*** | 30,523 | 4.84 | **2.05** | **2.16** | 3.39 | 4.43 → 1.98 | **1.68×** | N/A *(NP-only)* | **10.8** | 5.0% (5.0%m+0.0%b) | 8.2 | 0.01% | 83.47% | 0% | **41,628** (`matra_order`) | 11.6 ± 0.0 MB/s |
| **OpenAI o200k_base (GPT-4o)** | 200,019 | 4.45 | **2.28** | **2.28** | 2.50 | 2.63 → 2.23 | **1.81×** | 1.81× | **10.3** | 23.5% (22.8%m+0.7%b) | 7.8 | 0.00% | 100.0% | 100% | 0 *(clean)* | 45.3 ± 0.2 MB/s |
| **Sarvam-1 (68k Indic)** | 68,096 | 5.41 | **2.21** | **2.43** | 2.90 | 3.66 → 2.29 | **1.97×** | 1.69× | **9.6** | 9.4% (9.0%m+0.4%b) | 7.3 | 0.00% | 100.0% | 100% | 0 *(clean)* | 18.0 ± 0.3 MB/s |
| **Qwen3-Nepali (sidskarki)** | 166,925 | 4.74 | **2.88** | **3.09** | 2.97 | 3.01 → 3.81 | **2.79×** | 2.76× | **7.6** | 38.0% (7.4%m+30.6%b) | 5.8 | 0.00% | 100.0% | 100% | 0 *(clean)* | 11.2 ± 0.1 MB/s |
| **Qwen3.5-0.8B (248k)** | 248,077 | 4.72 | **3.39** | **3.30** | 3.44 | 2.79 → 3.20 | **2.56×** | 2.54× | **7.1** | 23.2% (16.5%m+6.7%b) | 5.4 | 0.00% | 100.0% | 100% | 0 *(clean)* | 11.4 ± 0.4 MB/s |
| **Llama 3.2 (128k)** | 128,256 | 4.69 | **3.69** | **3.70** | 3.29 | 2.85 → 3.30 | **2.88×** | 2.88× | **6.3** | 54.2% (52.9%m+1.4%b) | 4.8 | 0.00% | 100.0% | 100% | 0 *(clean)* | 9.7 ± 0.1 MB/s |
| **DeepSeek-V3 / R1** | 128,815 | 4.73 | **4.21** | **4.16** | 3.50 | 2.84 → 3.70 | **3.41×** | 3.35× | **5.6** | 44.0% (33.7%m+10.2%b) | 4.3 | 0.00% | 100.0% | 100% | 0 *(clean)* | 11.6 ± 0.0 MB/s |
| **Qwen3-1.7B** | 151,669 | 4.74 | **6.57** | **6.44** | 5.15 | 3.01 → 5.83 | **4.96×** | 4.90× | **3.6** | 69.4% (12.3%m+57.0%b) | 2.8 | 0.00% | 100.0% | 100% | 0 *(clean)* | 8.0 ± 0.1 MB/s |
| **Qwen2.5-0.5B** | 151,665 | 4.74 | **6.57** | **6.44** | 5.15 | 3.01 → 5.83 | **4.96×** | 4.90× | **3.6** | 69.4% (12.3%m+57.0%b) | 2.8 | 0.00% | 100.0% | 100% | 0 *(clean)* | 8.2 ± 0.0 MB/s |
| **OpenAI cl100k_base (GPT-4)** | 100,277 | 4.75 | **6.98** | **6.89** | 5.22 | 2.91 → 6.10 | **5.34×** | 5.33× | **3.4** | 78.0% (11.5%m+66.4%b) | 2.6 | 0.00% | 100.0% | 100% | 0 *(clean)* | 27.2 ± 0.2 MB/s |

*Notes:*
- `*` Encoder-only models with a `512`-token context limit (`~0.7–1.0` pages natively); `Pages / 8k` normalizes token density at `350` lexical words/page across all vocabularies.
- `%m` counts valid-UTF-8 tokens starting with a stranded Devanagari matra/halant; `%b` counts UTF-8 byte-fallback or mid-character split tokens (mutually exclusive so `%m + %b` sums without double-counting).
- `HimalayaAI BPE-*` byte-fallback (`~2.1–2.2%b`) likely comes from missing rare Devanagari chars (`ऐ`, `ऊ`, `ऋ`, `ः`, `॥`, `U+200D`) in its SentencePiece `character_coverage`.
- `XLM-RoBERTa-base` replaces `U+200D` (ZWJ in Nepali eyelash-ra like `पुर्‍याउने`) with an ASCII space (`99.97%` Dev+ZWJ preservation, `65` `whitespace_split` edits).
- `IndicBERTv2` has `0.00% <unk>`, `100.0%` Devanagari preservation, and **0 Devanagari matra/halant edits** — its `latin_mistranscode`/`whitespace_split` count reflects raw WordPiece `##` prefixes & `/` spacing left on decoded subwords (its `tokenizer.json` has `decoder: null`).
- `NepBERTa`'s `vocab.txt` actually contains 27k+ matra-intact tokens (including `नेपाल`), but the HF repo omits `tokenizer_config.json`, so default `AutoTokenizer.from_pretrained("NepBERTa/NepBERTa")` falls back to `BertTokenizer(do_lower_case=True, strip_accents=None)` (which follows `do_lower_case=True`) — stripping Devanagari vowel matras (`नेपाल` → `नपाल`, 96%+ genuine combining-mark deletions; pass `strip_accents=False` as a workaround).
