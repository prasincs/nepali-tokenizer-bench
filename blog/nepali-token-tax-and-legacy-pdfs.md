# The 5× Nepali Token Tax — and 4 Real Tokenizer Bugs We Found Across 17 LLMs

*An open, reproducible benchmark of 17 Nepali, Indic, and frontier multilingual tokenizers — from HimalayaAI BPE, IndicBERTv2, Gemma 4, Gemma 3, Sarvam-1, and OpenAI o200k/cl100k to Qwen3.5, Qwen3, Llama 3.2, DeepSeek-V3, XLM-RoBERTa, and NepBERTa — paired with pure-Rust `akshar` preprocessing on 355 grounded synthetic Nepali legal QA docs.*

> **Reproduce every number and chart in ~45 seconds (zero Rust compiler required):**  
> Open in Colab: https://colab.research.google.com/github/prasincs/nepali-tokenizer-bench/blob/main/colab/nepali_tokenizer_benchmark.ipynb  
> Benchmark repo: https://github.com/prasincs/nepali-tokenizer-bench  
> Upstream pure-Rust engine (`akshar`): https://github.com/prasincs/akshar

---

## Why I Built This Benchmark

While building [**`akshar`**](https://github.com/prasincs/akshar) — a 100% pure-Rust PDF & image converter for Nepali legal documents — I kept running into two compounding problems whenever people fine-tune or evaluate LLMs on Nepali law (Nepal Rajpatra, Supreme Court judgments, Muluki Dewani Sanhita, NRB directives):

1. **Before tokenization even begins**, decades of official Nepali PDFs aren't stored in Unicode Devanagari at all. They are encoded in legacy ASCII-mapped TrueType fonts (*Preeti*, *Kantipur*, *Fontasy Himali TT*, *Sagarmatha*, *Kanchan*, *PCS NEPALI*) or Private Use Area (`U+F0xx`) codepoints. *"नेपाल सरकारको निर्णय अनुसार..."* sits inside the PDF text layer as:
   ```text
   g]kfn ;/sf/sf] lg0f{o cg';f/ ldlt @)*!÷)$÷!% b]lv of] lgodfjnL nfu' x'g]5 .
   ```
   Every subword tokenizer — even the best Nepali-first BPE — silently encodes that into **4.4–5.4 garbage Latin/punctuation tokens per word**.
2. **Even after recovering canonical Unicode Devanagari**, LLM tokenizers impose wildly different **Nepali Token Costs** — spanning a **nearly 5× range** from `1.40` to `6.89` tokens per lexical word — and several widely used tokenizers have subtle, silent Devanagari bugs that only surface when you measure **per-token structural splits** and **character-level round-trip preservation**.

To make these trade-offs transparent and invite other Nepali/Indic NLP labs to submit their tokenizers, I built [`nepali-tokenizer-bench`](https://github.com/prasincs/nepali-tokenizer-bench): a standalone, zero-Rust, revision-pinned `uv` benchmark evaluating **17 tokenizers** across **355 grounded synthetic Nepali legal QA docs** (`chhatramani/nepal-legal-qa-benchmark_v1`, `test` split, CC-BY-4.0, generated from 9 Nepali statutes, **43,739 lexical words / 779 KB**, Markdown-stripped), **214 unique parallel Nepali↔English pairs** (16 literal legal clauses + 198 deduplicated `Helsinki-NLP/opus-100` `en-ne` test pairs, `2,788` English tokens), **18 multi-font legacy TTF clauses** (*Preeti*, *Fontasy Himali TT*, *PCS NEPALI*, and *PUA `U+F0xx`*), code-mixed legal citations, and Romanized Nepali.

---

## Finding 1: Up to 5.34× vs. English (5.03× Best-to-Worst Spread) — Which Open LLMs Win Today Without CPT

![Nepali Token Cost and Context Density](../charts/nepali_token_tax.png)

To avoid a classic benchmark trap (where a Nepali-only tokenizer like `NepBERTa` looks "~0.50× better than English" by token totals — `0.55×` by per-word ratio — simply because it shatters English into 3.99 tokens/word), Chart 1 normalizes every tokenizer's parallel Nepali token count against a **fixed English reference (`OpenAI o200k_base` = 2,788 tokens across 214 unique parallel NP↔EN pairs)** — keeping rankings strictly monotonic with actual Nepali token count.

Key results on the 355 grounded Nepali legal QA docs (Markdown-stripped) and 214 unique parallel pairs:

* **Worst tier (`4.96×–5.34×` English ref):** **`OpenAI cl100k_base` (GPT-4)** burns **6.89 tok/lexical word** (**3.4** normalized Rajpatra pages per 8k tokens), and **`Qwen2.5-0.5B`** / **`Qwen3-1.7B`** burn **6.44 t/lw** (**3.6** pages/8k).
* **Mid tier (`2.56×–3.41×`):** **`DeepSeek-V3 / R1`** (`4.16 t/lw`, `3.41×`, **5.6** pages/8k) and **`Llama 3.2`** (`3.70 t/lw`, `2.88×`, **6.3** pages/8k) improve moderately, while **`Qwen3.5-0.8B` (248k vocab)** cuts Qwen3/2.5's cost nearly in half to **`3.30 t/lw`** (`2.56×`, **7.1** pages/8k) with zero embedding resize or Continued Pre-Training — even beating **`sidskarki/qwen3-nepali-tokenizer`** (`2.79×`) on the 214 general+legal parallel pairs because `sidskarki`'s added Nepali tokens lack `Ġ` leading-space prefixes!
* **Best drop-in open & frontier LLMs (`1.64×–1.97×`):**
  * **`Gemma 4 (262k)` & `Gemma 3 (262k)`** tie as the strongest drop-in open general LLM tokenizers for Nepali today: **`2.13 t/lw`** (`1.64×`, **11.0** pages/8k, **35% fewer tokens than Qwen3.5**), only **8.0%** matra splits, **100%** exact round-trip, and **15.3–16.9 MB/s** per-doc CPU speed (Gemma 4 keeps Gemma 3's exact SentencePiece Nepali behavior).
  * **`OpenAI o200k_base` (GPT-4o / o3)** slashes GPT-4's Nepali cost **~3×** to **`2.28 t/lw`** (`1.81×`, **10.3** pages/8k) at a blistering **45.3 MB/s**.
  * **`Sarvam-1 (68k Indic)`** achieves **`2.43 t/lw`** (`1.97×`, **9.6** pages/8k, **9.4%** splits) in less than a third of Gemma 3's vocabulary size.
* **Best overall compression (`1.06×–1.22×`):** **`HimalayaAI BPE-128k / 100k / 64k`** reach **`1.40–1.47 t/lw`** (`1.06×–1.15×` parity with English, **16.0–16.7** normalized pages/8k — **4.6×** denser than Qwen3/2.5) at **23.6–25.2 MB/s** per-doc CPU speed, right alongside 512-token encoder **`IndicBERTv2 (AI4Bharat)`** (`1.47 t/lw`, `1.22×`).

---

## Finding 2: Up to 78% of Tokens Split Mid-Character or Mid-Akshara — Plus 4 Real Bugs

![Devanagari Pre-Tokenization Ceiling and Per-Doc Throughput](../charts/akshara_split_and_speed.png)

Devanagari is an *abugida* where each visual syllable (*akshara*) combines a base consonant with combining vowel signs (*matras* like `ा`, `ि`, `े`, `ु`) and *halant* (`्`), and every Devanagari codepoint takes **3 UTF-8 bytes**. Inspecting every single emitted token across all 355 docs exposed **four real-world failure modes**:

1. **Byte-level mid-character & matra shattering (`cl100k_base` 78.0%, `Qwen3/2.5` 69.4%, `Llama 3.2` 54.2%):**
   * On `cl100k_base` and `Qwen3/2.5`, **`57%–66%`** of emitted Nepali tokens aren't even valid standalone UTF-8 characters (decoding individually to `\uFFFD`).
   * On **`Llama 3.2`**, `52.9%` of tokens start with a stranded *matra* or *halant* because its `\p{L}+` pre-tokenization regex excludes `\p{M}` combining marks — gluing every *matra* onto the *following* consonant (`नेपाल` → `'न'`, `'ेप'`, `'ाल'`).
2. **Even the #1 winner (`HimalayaAI BPE-128k/100k/64k`) has a `character_coverage` gap (`2.1–2.2%b`):**
   * Inspecting its `<0xXX>` byte-fallback tokens revealed that HimalayaAI's SentencePiece vocabulary is missing six valid Devanagari / Nepali codepoints: **`ऐ` (`U+0910`), `ऊ` (`U+090A`), `ऋ` (`U+090B`), `ः` (`U+0903`), `॥` (`U+0965`), and `U+200D` (ZWJ)** — likely from training with SentencePiece's default `character_coverage=0.9995` instead of `1.0`.
   * On legal text, every single occurrence of **`ऐन`** (*Act/Statute*) explodes into **5 tokens**: `['▁', '<0xE0>', '<0xA4>', '<0x90>', 'न']` (and **`ऋण`** = *debt/loan* falls back to 3 raw bytes). Fixing `character_coverage=1.0` in a future build would drop HimalayaAI's byte-fallback to ~0%.
3. **`NepBERTa` silently deletes Devanagari vowel matras (`41,628` total edits — `17,155` `matra_order`, `13,337` `conjunct_halant`, `7,474` `reph_r`, `2,043` `nukta_bindu`; `83.47%` Dev preservation):**
   * Its `vocab.txt` actually contains 27k+ matra-intact tokens (including `नेपाल`), **but the HF repo omits `tokenizer_config.json`**, so default `AutoTokenizer.from_pretrained("NepBERTa/NepBERTa")` falls back to `BertTokenizer(do_lower_case=True, strip_accents=None)` (which follows `do_lower_case=True`) — treating Unicode combining marks (`\p{Mn}`) like Latin accents and stripping them outright (workaround: pass `strip_accents=False`):
     ```text
     IN : नेपाल सरकारको निर्णय अनुसार मिति २०८१/०४/१५ देखि यो नियमावली लागु हुनेछ ।
     OUT: नपाल सरकारको निरणय अनसार मिति २०८१ ०४ १५ दखि यो नियमावली लाग हनछ ।
     ```
4. **`XLM-RoBERTa-base` breaks Nepali eyelash-ra verbs (`65` edits classified as `whitespace_split`, `99.97%` Dev+ZWJ pres., `85%` exact RT):**
   * Its SentencePiece normalizer replaces **`U+200D` (ZERO WIDTH JOINER)** — mandatory in standard Nepali words like `पुर्‍याउने` and `पुर्‍याउँछ` — with an ASCII space (`पुर् याउने`), splitting single Nepali verbs into two tokens.

*(Meanwhile, `IndicBERTv2` has `0.00% <unk>`, `100.0%` Devanagari preservation, and **0 Devanagari matra/halant edits** — its `tokenizer.json` has `"decoder": null`, so `classify_akshara_errors` flags `26,560` `#` `latin_mistranscode` + `14,607` `whitespace_split` edits purely from raw WordPiece `##` prefixes & `/` spacing left on decoded subwords, completely distinct from `NepBERTa`'s `40,009` genuine Devanagari combining-mark deletions: `17,155` `matra_order` + `13,337` `conjunct_halant` + `7,474` `reph_r` + `2,043` `nukta_bindu`.)*

---

## Finding 3: Why Every Pipeline Still Needs an Upstream Pre-Tokenizer (`akshar`)

![Legacy TTF Before vs After akshar](../charts/akshar_before_after.png)

Subword tokenizers assume clean Unicode input. On our 18 multi-font legacy legal clauses (*Preeti*, *Fontasy Himali TT*, *PCS NEPALI*, and *PUA `U+F0xx`*):

* **`akshar` `v0.82.0`** auto-detected **18/18 (100.0%)** fonts correctly in pure Rust — eliminating **`1,027` raw akshara edits (dominant: `latin_mistranscode`, `770`) → `0` edits** (**`0.57 ms` across all 18 clauses, `~0.031 ms`/clause**, `2.18 MB/s`; Romanized IME `57.89 MB/s`; Unicode confidence lint across all 779 KB in `1.90 ms` / `411.0 MB/s`; `varnavinyas` editorial grammar check on the 16 literal legal clauses in `0.05 ms` / `68.4 MB/s`).
* For **HimalayaAI BPE-128k**, running `akshar` first drops token count from **5.09 garbage ASCII tokens/word → 1.35 real Devanagari tokens/word (−73.4%)** while turning unreadable glyph noise into valid Nepali.
* Notice the **irony on the right side of Chart 2**: on `Qwen3`, `Qwen2.5`, and `cl100k_base`, the green "After `akshar`" bar is *taller* (`4.74 → 6.57`) than raw Preeti — because 1-byte ASCII gibberish looks artificially "cheaper" than 3-byte UTF-8 Devanagari to a byte-splitting BPE! That's a great reminder never to optimize raw token counts without verifying Unicode validity.

---

## Reproduce & Submit Your Tokenizer

Zero Rust required (Linux `x86_64`/`aarch64` & macOS `arm64`, Python 3.11+):

```bash
git clone https://github.com/prasincs/nepali-tokenizer-bench.git
cd nepali-tokenizer-bench
curl -fsSL https://github.com/prasincs/akshar/releases/download/v0.82.0/pip-links.html -o /tmp/akshar-links.html
uv run --find-links /tmp/akshar-links.html --with "akshar-native==0.82.0" --with "akshar-sdk==0.82.0" bench.py
```

**Call for participation:** Building a Nepali, Devanagari, or Indic tokenizer (Yak, Ancoda, Krutrim, BharatGen, Gemma 4, custom SentencePiece/BPE)? Add an 8-line entry to [`tokenizers.json`](../tokenizers.json) and open a PR!

---

## Companion X / Show HN Launch Copy

### X Post / Thread Opener
> I benchmarked 17 LLM tokenizers on 355 real Nepal Law Commission statutory docs + legacy *Preeti*/*Himali*/*PCS* PDFs — and found a **5× token spread** plus **4 real Devanagari bugs**:
>
> • **GPT-4 (`cl100k`) & Qwen3/2.5:** `6.44–6.89` tok/word (**69%–78%** broken tokens, only **3.4–3.6 Rajpatra pages** per 8k context)
> • **Qwen3.5 (248k):** cuts Qwen3 in half (`3.30` t/w, `7.1` pages/8k), beating Llama 3.2 (`3.70`) & DeepSeek-V3 (`4.16`)
> • **Best drop-in open LLM:** **Gemma 4 & Gemma 3 (262k)** tie at `2.13` t/w (**11.0** pages/8k, only `8.0%` splits), ahead of GPT-4o `o200k` (`2.28`, `45 MB/s`) & Sarvam-1 (`2.43` in 68k vocab)
> • **#1 overall:** **HimalayaAI BPE-128k** (`1.40` t/w, **16.7** pages/8k, `24.6 MB/s`) — *but* we caught a `character_coverage` bug missing `ऐ`/`ऊ`/`ऋ`/`ः`, turning every `ऐन` ("Act") into 5 byte-fallback tokens!
> • Plus: **NepBERTa** strips Devanagari matras (`नेपाल`→`नपाल`, missing `tokenizer_config.json` defaults `strip_accents=True`), **XLM-R** turns Nepali ZWJ `पुर्‍याउने` into a space, & **Llama 3.2** leaves `52.9%` stranded matras
> • Upstream: pure-Rust **`akshar`** (`v0.81.0`, zero-Rust wheels) auto-detects 18/18 legacy TTF/PUA clauses (1,027 raw edits → 2), drops HimalayaAI `5.09 → 1.35` t/w (−73.4%), and classifies every tokenizer's round-trip failures via `classify_akshara_errors`
>
> Reproducible repo + 1-click Colab + 8-line PR leaderboard:
> https://github.com/prasincs/nepali-tokenizer-bench
> Powered by `akshar`: https://github.com/prasincs/akshar

### Show HN Title
* **Show HN:** *Benchmarking 17 LLM tokenizers on Nepali law: a 5× token tax, 4 Devanagari bugs, and legacy PDF recovery*
