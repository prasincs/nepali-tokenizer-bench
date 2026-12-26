#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "transformers>=4.48",
#   "sentencepiece>=0.2",
#   "tiktoken>=0.8",
#   "datasets>=3.0",
#   "protobuf>=5.0",
#   "huggingface-hub>=0.28",
#   "matplotlib>=3.9",
# ]
# ///
"""Reproducible Nepali Legal & Mixed-Script Tokenizer Benchmark.

Evaluates 17 Nepali, Indic, and frontier multilingual tokenizers across 6 slices:
  1. Multi-Font Legacy TTF Legal (Preeti, Fontasy Himali TT, PCS NEPALI, PUA U+F0xx) — raw vs. akshar auto-detect
  2. Grounded Nepali Legal QA (chhatramani/nepal-legal-qa-benchmark_v1 test split, 355 docs, CC-BY-4.0, Markdown-stripped)
     [falls back to bundled synthetic statutory slice with --offline]
  3. Parallel Nepali <-> English Pairs (16 literal legal clauses + deduplicated OPUS-100 en-ne test pairs)
  4. Code-Mixed Nepali Legal + English Citations + BS Dates
  5. Romanized Nepali — raw vs. akshar Romanized IME
  6. Parallel English Legal Baseline

Methodological safeguards:
  - Per-document encoding avoids SentencePiece L2 thrashing & synthetic separator injection
  - Lexical word count excludes standalone punctuation (e.g. Nepali danda `।`) while preserving
    decimals (`8.50%`), dates (`२०८१/०४/१५`), hyphenated words (`thirty-five`), and contractions (`owner's`)
  - Cross-Tokenizer Nepali Cost (`NP(t) ÷ EN_ref`, fixed o200k_base English baseline) is strictly
    monotonic with Nepali token count and immune to broken English vocabularies (like NepBERTa)
  - Devanagari + ZWJ/ZWNJ Character Preservation (%) distinguishes destructive WordPiece matra
    stripping (NepBERTa) and ZWJ-to-space rewriting (XLM-RoBERTa) from harmless punctuation spacing
  - Non-circular legacy TTF evaluation against independent `expected_unicode` ground truth
  - Warm-up + median (p50) & quantiles IQR throughput across all timed benchmarks
  - True --offline mode via explicit SentencePiece filenames, pinned revisions, and local_files_only=True

Usage (zero Rust required):
  curl -fsSL https://github.com/prasincs/akshar/releases/latest/download/pip-links.html -o /tmp/akshar-links.html
  uv run --find-links /tmp/akshar-links.html --with "akshar-native>=0.81.0" --with "akshar-sdk>=0.81.0" bench.py
"""

from __future__ import annotations

import argparse
import difflib
import importlib.metadata
import json
import platform
import re
import statistics
import time
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import matplotlib
import sentencepiece as spm
import tiktoken
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
RESULTS_DIR = ROOT / "results"
CHARTS_DIR = ROOT / "charts"

# Pinned open Hugging Face dataset revisions for deterministic reproducibility
HF_LEGAL_DATASET = "chhatramani/nepal-legal-qa-benchmark_v1"
HF_LEGAL_REVISION = "fe5c3a9044ed6704feb7a8b028fd8eb2b3585336"
HF_PARALLEL_DATASET = "Helsinki-NLP/opus-100"
HF_PARALLEL_REVISION = "805090dc28bf78897da9641cdf08b61287580df9"
HF_PARALLEL_PARQUET = "en-ne/test-00000-of-00001.parquet"

# Standardized A4/B5 Nepal Rajpatra gazette density constant (lexical words per page)
WORDS_PER_LEGAL_PAGE = 350
CONTEXT_WINDOW = 8192

# Split only on whitespace, Devanagari dandas (`।`, `॥`), and em/en dashes — preserving internal
# punctuation inside decimals (`8.50%`), dates (`2081/04/15`), hyphenations (`thirty-five`), and contractions (`owner's`).
_LEXICAL_SPLIT_RE = re.compile(r"[\s\u0964\u0965—–]+")
_MD_HEADING_RE = re.compile(r"(?m)^#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"(?m)^\s*[-*+]\s+")
_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)")
_MD_CODE_RE = re.compile(r"`([^`]+)`")


def strip_markdown(text: str) -> str:
    """Remove LLM Markdown formatting tokens (headings, bold, bullets, inline code) while keeping prose."""
    out = _MD_HEADING_RE.sub("", text)
    out = _MD_BULLET_RE.sub("", out)
    out = _MD_BOLD_RE.sub(lambda m: m.group(1) or m.group(2) or "", out)
    out = _MD_ITALIC_RE.sub(r"\1", out)
    out = _MD_CODE_RE.sub(r"\1", out)
    return "\n".join(ln.strip() for ln in out.splitlines() if ln.strip())


def count_lexical_words(text: str) -> int:
    """Count lexical words excluding standalone punctuation tokens while preserving dates/decimals/hyphens."""
    return sum(
        1
        for tok in _LEXICAL_SPLIT_RE.split(text)
        if tok and any(unicodedata.category(ch)[0] in ("L", "N") for ch in tok)
    )


def is_devanagari_or_joiner(ch: str) -> bool:
    """Devanagari block (U+0900..U+097F) plus ZWJ/ZWNJ (mandatory for Nepali eyelash-ra)."""
    cp = ord(ch)
    return (0x0900 <= cp <= 0x097F) or cp in (0x200C, 0x200D)


def is_devanagari_combining_mark(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x0901 <= cp <= 0x0903
        or 0x093A <= cp <= 0x094F
        or 0x0951 <= cp <= 0x0957
        or 0x0962 <= cp <= 0x0963
    )


def devanagari_char_preservation(src: str, decoded: str) -> float:
    """Fraction of source Devanagari + ZWJ/ZWNJ codepoints preserved in order after round-trip."""
    s_dev = [c for c in unicodedata.normalize("NFC", src) if is_devanagari_or_joiner(c)]
    d_dev = [c for c in unicodedata.normalize("NFC", decoded) if is_devanagari_or_joiner(c)]
    if not s_dev:
        return 100.0
    matched = sum(
        block.size
        for block in difflib.SequenceMatcher(None, s_dev, d_dev, autojunk=False).get_matching_blocks()
    )
    return 100.0 * matched / len(s_dev)


def load_akshar() -> tuple[Any, str]:
    try:
        from akshar_sdk import direct  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "akshar-native / akshar-sdk not found in environment.\n"
            "Install zero-Rust prebuilt wheels from GitHub Releases:\n"
            "  curl -fsSL https://github.com/prasincs/akshar/releases/latest/download/pip-links.html -o /tmp/akshar-links.html\n"
            "  uv run --find-links /tmp/akshar-links.html --with akshar-native --with akshar-sdk bench.py"
        ) from exc
    try:
        pkg_ver = importlib.metadata.version("akshar-native")
    except importlib.metadata.PackageNotFoundError:
        pkg_ver = str(direct.version())
    return direct, pkg_ver


@dataclass
class TokenizerBackend:
    id: str
    label: str
    repo: str
    family: str
    backend: str
    notes: str
    vocab_size: int
    max_seq_len: int | None
    monolingual_nepali: bool
    encode: Callable[[str], list[int]]
    decode: Callable[[list[int]], str]
    inspect_piece: Callable[[int], tuple[str, bool]]  # (stripped_text, is_utf8_byte_fallback_or_split)
    unk_id: int | None


def load_backend(entry: dict[str, Any], offline: bool = False) -> TokenizerBackend:
    repo = str(entry["repo"])
    backend_kind = str(entry.get("backend", "hf"))
    max_seq_len = entry.get("max_seq_len")
    mono_np = bool(entry.get("monolingual_nepali", False))

    if backend_kind == "tiktoken":
        enc = tiktoken.get_encoding(repo)

        def _inspect_tk(tid: int, e: Any = enc) -> tuple[str, bool]:
            raw: bytes = e.decode_single_token_bytes(tid)
            try:
                text = raw.decode("utf-8")
                return text.lstrip(" "), False
            except UnicodeDecodeError:
                return "", True

        return TokenizerBackend(
            id=str(entry["id"]),
            label=str(entry["label"]),
            repo=repo,
            family=str(entry.get("family", "")),
            backend="tiktoken",
            notes=str(entry.get("notes", "")),
            vocab_size=enc.n_vocab,
            max_seq_len=max_seq_len,
            monolingual_nepali=mono_np,
            encode=lambda s, e=enc: list(e.encode(s, disallowed_special=())),
            decode=lambda ids, e=enc: str(e.decode(ids)),
            inspect_piece=_inspect_tk,
            unk_id=None,
        )

    if backend_kind == "spm":
        filename = entry.get("filename")
        if not filename:
            raise ValueError(f"SPM entry {entry['id']} must specify 'filename' in tokenizers.json for offline reproducibility")
        revision = entry.get("revision")
        path = hf_hub_download(repo, str(filename), revision=revision, local_files_only=offline)
        sp = spm.SentencePieceProcessor(model_file=path)

        def _inspect_spm(tid: int, p: Any = sp) -> tuple[str, bool]:
            piece = str(p.id_to_piece(tid))
            if piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
                try:
                    byte_val = int(piece[3:5], 16)
                except ValueError:
                    return "", True
                # 0x00..0x7F are complete 1-byte ASCII chars (e.g. <0x0A> newline);
                # >= 0x80 are multi-byte UTF-8 byte-fallback fragments.
                return (chr(byte_val).lstrip(" "), False) if byte_val < 0x80 else ("", True)
            return piece.lstrip("▁"), False

        return TokenizerBackend(
            id=str(entry["id"]),
            label=str(entry["label"]),
            repo=repo,
            family=str(entry.get("family", "")),
            backend="spm",
            notes=str(entry.get("notes", "")),
            vocab_size=sp.get_piece_size(),
            max_seq_len=max_seq_len,
            monolingual_nepali=mono_np,
            encode=lambda s, p=sp: list(p.encode(s, out_type=int)),
            decode=lambda ids, p=sp: str(p.decode(ids)),
            inspect_piece=_inspect_spm,
            unk_id=sp.unk_id(),
        )

    revision = entry.get("revision")
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=offline)

    def _inspect_hf(tid: int, t: Any = tok) -> tuple[str, bool]:
        s = str(t.decode([tid], skip_special_tokens=False))
        if "\ufffd" in s:
            return "", True
        return s.lstrip(" ▁Ġ#"), False

    return TokenizerBackend(
        id=str(entry["id"]),
        label=str(entry["label"]),
        repo=repo,
        family=str(entry.get("family", "")),
        backend="hf",
        notes=str(entry.get("notes", "")),
        vocab_size=len(tok),
        max_seq_len=max_seq_len,
        monolingual_nepali=mono_np,
        encode=lambda s, t=tok: list(t.encode(s, add_special_tokens=False)),
        decode=lambda ids, t=tok: str(t.decode(ids, skip_special_tokens=True)),
        inspect_piece=_inspect_hf,
        unk_id=tok.unk_token_id,
    )


@dataclass
class TokenizerResult:
    id: str
    label: str
    repo: str
    family: str
    vocab_size: int
    max_seq_len: int | None
    monolingual_nepali: bool
    raw_legacy_tok_per_word: float
    akshar_legacy_tok_per_word: float
    legacy_token_reduction_pct: float
    hf_statutory_np_tok_per_word: float
    parallel_np_tok_per_word: float
    parallel_en_tok_per_word: float
    cross_tokenizer_np_cost: float  # parallel_NP_tokens(t) / EN_ref_tokens (o200k_base) — strictly monotonic!
    self_parallel_ratio: float | None  # parallel_NP_tokens(t) / parallel_EN_tokens(t) (None if monolingual)
    code_mixed_tok_per_word: float
    romanized_raw_tok_per_word: float
    romanized_ime_tok_per_word: float
    rajpatra_pages_per_8k: float
    bytes_per_token_np: float
    matra_split_pct: float  # valid-UTF-8 tokens starting with stranded matra/halant
    utf8_byte_split_pct: float  # UTF-8 byte-fallback or mid-char byte split tokens
    unk_rate_pct: float
    devanagari_preservation_pct: float
    roundtrip_exact_pct: float
    akshara_rt_total_edits: int
    akshara_rt_dominant_kind: str | None
    akshara_rt_taxonomy: dict[str, int]
    encode_mb_per_s_p50: float
    encode_mb_per_s_iqr: float


_TAXONOMY_KEYS = (
    "whitespace_split",
    "matra_order",
    "conjunct_halant",
    "reph_r",
    "nukta_bindu",
    "digit_script",
    "latin_mistranscode",
    "consonant_vowel",
    "punctuation_other",
)


def measure_structural_metrics(
    tb: TokenizerBackend, docs: list[str], direct: Any
) -> tuple[float, float, float, float, float, int, str | None, dict[str, int]]:
    """Compute matra-split %, UTF-8 byte-split/fallback %, <unk> %, Dev+ZWJ pres %, exact RT %,
    and aggregate akshar's pure-Rust 9-category AksharaErrorTaxonomy across all docs."""
    total_tokens = 0
    matra_lead_tokens = 0
    utf8_broken_tokens = 0
    unk_tokens = 0
    exact_docs = 0
    total_dev_chars = 0
    preserved_dev_chars = 0.0
    tax_totals: dict[str, int] = {k: 0 for k in _TAXONOMY_KEYS}
    total_edits = 0

    for doc in docs:
        ids = tb.encode(doc)
        total_tokens += len(ids)
        for tid in ids:
            if tb.unk_id is not None and tid == tb.unk_id:
                unk_tokens += 1
            piece, is_broken_utf8 = tb.inspect_piece(tid)
            if is_broken_utf8:
                utf8_broken_tokens += 1
            elif piece and is_devanagari_combining_mark(piece[0]):
                matra_lead_tokens += 1
        decoded = tb.decode(ids)
        src_dev_len = sum(1 for c in unicodedata.normalize("NFC", doc) if is_devanagari_or_joiner(c))
        if src_dev_len > 0:
            total_dev_chars += src_dev_len
            preserved_dev_chars += (devanagari_char_preservation(doc, decoded) / 100.0) * src_dev_len
        if " ".join(unicodedata.normalize("NFC", decoded).split()) == " ".join(
            unicodedata.normalize("NFC", doc).split()
        ):
            exact_docs += 1
        else:
            err = direct.classify_akshara_errors(doc, decoded)
            total_edits += int(err["total_edits"])
            for k in _TAXONOMY_KEYS:
                tax_totals[k] += int(err[k])

    denom = max(total_tokens, 1)
    weighted_pres = 100.0 * preserved_dev_chars / max(total_dev_chars, 1)
    dominant: str | None = None
    if total_edits > 0:
        dominant = max(_TAXONOMY_KEYS, key=lambda k: tax_totals[k])
    return (
        100.0 * matra_lead_tokens / denom,
        100.0 * utf8_broken_tokens / denom,
        100.0 * unk_tokens / denom,
        weighted_pres,
        100.0 * exact_docs / max(len(docs), 1),
        total_edits,
        dominant,
        tax_totals,
    )


def load_hf_statutory_corpus() -> tuple[list[str], str]:
    """Load all 355 Nepali legal QA docs from chhatramani/nepal-legal-qa-benchmark_v1 test split (Markdown-stripped)."""
    from datasets import load_dataset

    ds = load_dataset(HF_LEGAL_DATASET, split="test", revision=HF_LEGAL_REVISION)
    np_texts: list[str] = []
    for row in ds:
        if row.get("language") == 1:
            combined = f"{row.get('instruction', '').strip()}\n{row.get('output', '').strip()}".strip()
            cleaned = strip_markdown(combined)
            if cleaned:
                np_texts.append(cleaned)
    return np_texts, f"{HF_LEGAL_DATASET}@{HF_LEGAL_REVISION[:7]} (test, Nepali, 355 docs, Markdown-stripped)"


def load_hf_parallel_corpus(
    bundled_np: list[str], bundled_en: list[str]
) -> tuple[list[str], list[str], str, str]:
    """Load deduplicated, clean multi-word Devanagari Nepali <-> English pairs from pinned OPUS-100 en-ne
    test parquet and prepend the 16 bundled literal legal clauses."""
    from datasets import load_dataset

    ds = load_dataset(
        HF_PARALLEL_DATASET,
        data_files={"test": HF_PARALLEL_PARQUET},
        split="test",
        revision=HF_PARALLEL_REVISION,
    )
    np_out = list(bundled_np)
    en_out = list(bundled_en)
    seen: set[tuple[str, str]] = set(zip(bundled_np, bundled_en))
    trailing_latin_re = re.compile(r"[\u0964\u0965.?!]\s*[A-Za-z]{2,}")
    for row in ds:
        tr = row.get("translation") or {}
        en = str(tr.get("en", "")).strip()
        ne = str(tr.get("ne", "")).strip()
        # Require clean multi-word prose without printf placeholders (%s, %d, %Id), duplicates,
        # or concatenated untranslated GNOME UI suffixes (e.g. `…छैन ।create new folder`).
        if (
            "%" in en
            or "%" in ne
            or len(en.split()) < 6
            or len(ne.split()) < 5
            or trailing_latin_re.search(ne)
            or (ne, en) in seen
        ):
            continue
        dev = sum(1 for c in ne if 0x0900 <= ord(c) <= 0x097F)
        ascii_alpha = sum(1 for c in ne if c.isascii() and c.isalpha())
        if dev / max(len(ne), 1) >= 0.65 and ascii_alpha <= 6:
            seen.add((ne, en))
            np_out.append(ne)
            en_out.append(en)
    total = len(np_out)
    src = f"16 literal legal clauses + {total - len(bundled_np)} unique OPUS-100 en-ne test pairs ({HF_PARALLEL_DATASET}@{HF_PARALLEL_REVISION[:7]})"
    short = f"{total} Parallel NP↔EN Pairs"
    return np_out, en_out, src, short


def family_color(fam: str) -> str:
    palette = {
        "Himalaya AI": "#0F766E",      # deep teal
        "Sarvam AI": "#0284C7",        # sky blue
        "AI4Bharat": "#0369A1",        # ocean blue
        "Google Gemma": "#16A34A",     # emerald green
        "Meta / XLM-R": "#6366F1",     # indigo
        "NepBERTa": "#D97706",         # amber
        "OpenAI": "#334155",           # slate charcoal (distinct from HimalayaAI!)
        "Qwen3 + Delta": "#9333EA",    # purple
        "Qwen3.5": "#2563EB",          # royal blue
        "Qwen3": "#DC2626",            # crimson red
        "Qwen2.5": "#EF4444",          # red
        "DeepSeek": "#EA580C",         # orange-red
        "Meta Llama": "#BE185D",       # magenta-rose
    }
    return palette.get(fam, "#64748B")


def display_label(r: TokenizerResult) -> str:
    return f"{r.label}*" if r.max_seq_len and r.max_seq_len <= 512 else r.label


def generate_charts(
    results: list[TokenizerResult],
    akshar_stats: dict[str, Any],
    corpus_short: str,
    parallel_short: str,
) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )

    ordered = sorted(results, key=lambda r: r.hf_statutory_np_tok_per_word)
    labels = [display_label(r) for r in ordered]
    costs = [r.cross_tokenizer_np_cost for r in ordered]
    pages = [r.rajpatra_pages_per_8k for r in ordered]
    colors = [family_color(r.family) for r in ordered]
    y = list(range(len(labels)))

    # Chart 1: Cross-Tokenizer Nepali Cost (vs fixed o200k EN ref) & Normalized Pages per 8,192 Tokens
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 8.0), sharey=True)
    fig.patch.set_facecolor("white")

    bars1 = ax1.barh(y, costs, color=colors, height=0.68, alpha=0.92)
    for bar, r in zip(bars1, ordered):
        if r.monolingual_nepali:
            bar.set_hatch("///")
            bar.set_edgecolor("#78350F")
    ax1.axvline(1.0, color="#475569", linestyle=":", linewidth=1.2)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlabel("Nepali Parallel Tokens ÷ Reference English Tokens (o200k_base) — Lower is better", fontsize=9.2)
    ax1.set_title(f"Cross-Tokenizer Nepali Token Cost ({parallel_short})", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(axis="x", zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_xlim(0, max(costs) * 1.32)
    for i, (cost, r) in enumerate(zip(costs, ordered)):
        extra = " [NP-only]" if r.monolingual_nepali else ""
        ax1.text(cost + 0.08, i, f"{cost:.2f}× ({r.hf_statutory_np_tok_per_word:.2f} t/lw){extra}", va="center", fontsize=8.1, color="#1E293B")

    bars2 = ax2.barh(y, pages, color=colors, height=0.68, alpha=0.92)
    for bar, r in zip(bars2, ordered):
        if r.max_seq_len and r.max_seq_len <= 512:
            bar.set_alpha(0.65)
            bar.set_hatch("..")
            bar.set_edgecolor("#334155")
    ax2.set_xlabel(f"Normalized Pages per 8,192 Tokens ({WORDS_PER_LEGAL_PAGE} lexical w/page) — Higher is better", fontsize=9.2)
    ax2.set_title(f"Normalized Context Density ({corpus_short})", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(axis="x", zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_xlim(0, max(pages) * 1.24)
    for i, pg in enumerate(pages):
        ax2.text(pg + 0.3, i, f"{pg:.1f} pages", va="center", fontsize=8.1, color="#1E293B")

    fig.suptitle(
        f"Nepali Legal Tokenizer Benchmark ({len(results)} Tokenizers) — Token Cost & Context Density",
        fontsize=12.8,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.008,
        "*512-token encoder-only models (IndicBERTv2, XLM-RoBERTa, NepBERTa): native limit is ~0.7–1.0 pages; 8k bar normalizes token density across vocabularies. Hatched NepBERTa = Nepali-only vocab (83.5% Dev char pres.).",
        ha="center",
        fontsize=8.0,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    for ext in ("png", "svg"):
        fig.savefig(CHARTS_DIR / f"nepali_token_tax.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Before vs After akshar on Multi-Font Legacy TTF Legal Text
    fig, ax = plt.subplots(figsize=(14.5, 6.1))
    fig.patch.set_facecolor("white")
    x = list(range(len(ordered)))
    width = 0.38
    raw_vals = [r.raw_legacy_tok_per_word for r in ordered]
    clean_vals = [r.akshar_legacy_tok_per_word for r in ordered]

    b1 = ax.bar([i - width / 2 for i in x], raw_vals, width, label="Raw Legacy TTF (Preeti / Himali / PCS / PUA — broken ASCII tokens, semantically invalid)", color="#94A3B8")
    b2 = ax.bar([i + width / 2 for i in x], clean_vals, width, label="After akshar Auto-Detect Normalization (canonical Unicode Devanagari)", color="#0F766E")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylabel("Tokens per Canonical Nepali Lexical Word", fontsize=10)
    ax.set_title(
        f"Legacy Nepali TTF Legal Clauses: Raw ASCII Garbage vs. akshar Auto-Detect ({akshar_stats['auto_detect_correct']}/{akshar_stats['auto_detect_total']} font accuracy, {akshar_stats['transcode_mb_per_s']:.1f} MB/s)",
        fontsize=11.3,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(max(raw_vals), max(clean_vals)) * 1.24)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    # Explicit annotation preempting why Qwen3/2.5/cl100k bars rise after normalization
    ax.annotate(
        "Why right-side bars rise:\n1-byte ASCII gibberish is artificially 'cheaper'\nthan 3-byte UTF-8 Devanagari on byte-splitting BPEs\n— even though raw Preeti is unreadable to the LLM.",
        xy=(len(ordered) - 2, clean_vals[-2]),
        xytext=(len(ordered) - 6.8, max(clean_vals) * 1.02),
        fontsize=8.2,
        color="#7F1D1D",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "linewidth": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.1, "connectionstyle": "arc3,rad=-0.12"},
    )

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0, color="#475569")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0, color="#0F766E", fontweight="bold")

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(CHARTS_DIR / f"akshar_before_after.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Chart 3: Devanagari Fragmentation & Clean Non-Overlapping Pareto Scatter
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 8.0))
    fig.patch.set_facecolor("white")

    matra_vals = [r.matra_split_pct for r in ordered]
    utf8_vals = [r.utf8_byte_split_pct for r in ordered]

    ax1.barh(y, matra_vals, color="#F59E0B", height=0.68, label="Valid-UTF-8 stranded Matra / Halant lead (%)")
    ax1.barh(y, utf8_vals, left=matra_vals, color="#DC2626", height=0.68, label="UTF-8 Byte-Fallback / Mid-Char Split (%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.0)
    ax1.invert_yaxis()
    ax1.set_xlabel("% of Emitted Nepali Tokens Splitting an Akshara or Using UTF-8 Byte Fallback", fontsize=9.3)
    ax1.set_title("Devanagari Pre-Tokenization Ceiling (All 355 Docs)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(axis="x", zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_xlim(0, max(m + u for m, u in zip(matra_vals, utf8_vals)) * 1.24 + 2)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4)
    for i, (m, u) in enumerate(zip(matra_vals, utf8_vals)):
        ax1.text(m + u + 0.8, i, f"{m + u:.1f}%", va="center", fontsize=8.1, color="#1E293B")

    # Explicit, collision-free label placement using axes-aware offsets & leader lines
    max_x = max(r.hf_statutory_np_tok_per_word for r in ordered) + 0.9
    max_y = max(r.encode_mb_per_s_p50 for r in ordered) * 1.14
    ax2.set_xlim(0.7, max_x)
    ax2.set_ylim(0, max_y)

    # Hand-tuned clean anchor offsets (dx_pts, dy_pts, ha) per tokenizer ID for crisp zero-overlap layout
    label_layout: dict[str, tuple[float, float, str]] = {
        "openai-o200k": (10, -2, "left"),
        "openai-cl100k": (-12, 12, "right"),
        "himalaya-bpe-64k": (14, 14, "left"),
        "himalaya-bpe-128k": (14, 2, "left"),
        "himalaya-bpe-100k": (14, -9, "left"),
        "indicbert-v2": (54, -18, "left"),
        "sarvam-1": (12, 4, "left"),
        "gemma-3": (-14, 8, "right"),
        "gemma-4": (14, -4, "left"),
        "xlm-roberta-base": (10, -4, "left"),
        "nepberta": (-10, -10, "right"),
        "qwen35-0.8b": (10, 14, "left"),
        "qwen3-nepali-sidskarki": (-4, -18, "center"),
        "deepseek-v3": (10, 6, "left"),
        "llama-3": (10, -12, "left"),
        "qwen3-1.7b": (-12, 12, "right"),
        "qwen25-0.5b": (-12, -12, "right"),
    }

    for r, col in zip(ordered, colors):
        px, py = r.hf_statutory_np_tok_per_word, r.encode_mb_per_s_p50
        ax2.scatter(px, py, s=95, color=col, edgecolors="#0F172A", linewidth=0.75, zorder=4)
        dx, dy, ha = label_layout.get(r.id, (8, 4, "left"))
        ax2.annotate(
            display_label(r),
            (px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.0,
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.75},
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.7, "shrinkA": 0, "shrinkB": 4},
            zorder=5,
        )

    ax2.set_xlabel("Statutory Nepali Fertility (tokens / lexical word) — Lower is better", fontsize=9.3)
    ax2.set_ylabel("Per-Doc Median CPU Encode Speed (MB/s, p50, batch=1) — Higher is better", fontsize=9.3)
    ax2.set_title("Compression vs. Per-Document CPU Throughput", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(True, zorder=0)
    ax2.set_axisbelow(True)

    fig.suptitle(
        "Why Devanagari Splits Hurt LLMs: Akshara Fragmentation & Per-Doc CPU Speed",
        fontsize=12.8,
        fontweight="bold",
        y=0.97,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.93))
    for ext in ("png", "svg"):
        fig.savefig(CHARTS_DIR / f"akshara_split_and_speed.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_markdown_leaderboard(results: list[TokenizerResult], akshar_stats: dict[str, Any], meta: dict[str, Any], out_dir: Path = RESULTS_DIR) -> str:
    ordered = sorted(results, key=lambda r: r.hf_statutory_np_tok_per_word)
    lines = [
        "# Nepali Legal & Mixed-Script Tokenizer Leaderboard",
        "",
        f"> Generated `{meta['generated_at']}` on `{meta['platform']}` using `akshar-native` `{akshar_stats['package_version']}` "
        f"| Statutory corpus: `{meta['statutory_corpus_source']}` ({meta['statutory_docs']} docs, {meta['statutory_lexical_words']:,} lexical words, {meta['statutory_bytes']:,} B) "
        f"| Reference English parallel baseline (`o200k_base`): `{meta['ref_en_tokens']:,}` tokens across `{meta['parallel_corpus_source']}`.",
        "",
        "## 1. Upstream Pure-Rust `akshar` Pre-Tokenizer (Auto-Detect Font, Median over Trials)",
        "",
        "| Stage | Input Size | Median Latency | Throughput / Result |",
        "| :--- | ---: | ---: | :--- |",
        f"| Multi-Font Auto-Detect Accuracy (Preeti + Himali + PCS + PUA) | {akshar_stats['auto_detect_total']} clauses | — | **{akshar_stats['auto_detect_correct']}/{akshar_stats['auto_detect_total']} ({akshar_stats['auto_detect_accuracy_pct']:.1f}%)** |",
        f"| Auto-Detect + Transcode Legacy TTF (all {akshar_stats['auto_detect_total']} clauses) | {akshar_stats['legacy_bytes']:,} B | **{akshar_stats['transcode_ms']:.2f} ms** | **{akshar_stats['transcode_mb_per_s']:.2f} MB/s** (`~{akshar_stats['transcode_ms']/akshar_stats['auto_detect_total']:.3f} ms`/clause) |",
        f"| Romanized Nepali IME (all 8 clauses) | {akshar_stats['romanized_bytes']:,} B | **{akshar_stats['romanized_ms']:.2f} ms** | **{akshar_stats['romanized_mb_per_s']:.2f} MB/s** |",
        f"| Unicode Confidence Lint (all {meta['statutory_docs']} statutory docs) | {akshar_stats['statutory_bytes']:,} B | **{akshar_stats['lint_ms']:.2f} ms** | **{akshar_stats['lint_mb_per_s']:.1f} MB/s** (`score = {akshar_stats['confidence_score']:.3f}`) |",
        f"| `varnavinyas` Editorial Grammar Check (16 literal legal clauses) | {akshar_stats['grammar_bytes']:,} B | **{akshar_stats['grammar_ms']:.2f} ms** | **{akshar_stats['grammar_mb_per_s']:.1f} MB/s** (`{akshar_stats['grammar_issues']}` notes) |",
        f"| `classify_akshara_errors` vs. Independent Ground Truth | {akshar_stats['auto_detect_total']} clauses | — | **{akshar_stats['raw_legacy_total_edits']:,} raw edits** (dominant: `{akshar_stats['raw_legacy_dominant_kind']}`, {akshar_stats['raw_legacy_taxonomy'].get(akshar_stats['raw_legacy_dominant_kind'] or '', 0)}) → **{akshar_stats['akshar_legacy_total_edits']} edits** after `akshar` |",
        "",
        "## 2. Subword Tokenizer Benchmark (Sorted by Real Statutory Nepali Fertility)",
        "",
        "| Tokenizer | Vocab | Raw TTF *(garbage)* | After `akshar` | Statutory NP *(t/lw)* | Mixed NP+EN | Romanized *(raw → IME)* | NP Cost *(÷o200k EN)* | Self Ratio *(NP÷EN)* | Pages / 8k | Akshara / Byte Split | B/tok | `<unk>` | Dev+ZWJ Pres. | Exact RT | Akshara RT Edits *(akshar classifier)* | Per-Doc Speed *(p50 ± IQR)* |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |",
    ]
    for r in ordered:
        split_total = r.matra_split_pct + r.utf8_byte_split_pct
        self_str = "N/A *(NP-only)*" if r.self_parallel_ratio is None else f"{r.self_parallel_ratio:.2f}×"
        err_str = (
            "0 *(clean)*"
            if r.akshara_rt_total_edits == 0
            else f"**{r.akshara_rt_total_edits:,}** (`{r.akshara_rt_dominant_kind}`)"
        )
        pres_str = "100.0%" if r.devanagari_preservation_pct >= 99.995 else f"{r.devanagari_preservation_pct:.2f}%"
        lines.append(
            f"| **{display_label(r)}** | {r.vocab_size:,} | {r.raw_legacy_tok_per_word:.2f} | "
            f"**{r.akshar_legacy_tok_per_word:.2f}** | **{r.hf_statutory_np_tok_per_word:.2f}** | "
            f"{r.code_mixed_tok_per_word:.2f} | {r.romanized_raw_tok_per_word:.2f} → {r.romanized_ime_tok_per_word:.2f} | "
            f"**{r.cross_tokenizer_np_cost:.2f}×** | {self_str} | **{r.rajpatra_pages_per_8k:.1f}** | "
            f"{split_total:.1f}% ({r.matra_split_pct:.1f}%m+{r.utf8_byte_split_pct:.1f}%b) | "
            f"{r.bytes_per_token_np:.1f} | {r.unk_rate_pct:.2f}% | "
            f"{pres_str} | {r.roundtrip_exact_pct:.0f}% | "
            f"{err_str} | "
            f"{r.encode_mb_per_s_p50:.1f} ± {r.encode_mb_per_s_iqr:.1f} MB/s |"
        )
    lines.extend(
        [
            "",
            "*Notes:*",
            "- `*` Encoder-only models with a `512`-token context limit (`~0.7–1.0` pages natively); `Pages / 8k` normalizes token density at `350` lexical words/page across all vocabularies.",
            "- `%m` counts valid-UTF-8 tokens starting with a stranded Devanagari matra/halant; `%b` counts UTF-8 byte-fallback or mid-character split tokens (mutually exclusive so `%m + %b` sums without double-counting).",
            "- `HimalayaAI BPE-*` byte-fallback (`~2.1–2.2%b`) likely comes from missing rare Devanagari chars (`ऐ`, `ऊ`, `ऋ`, `ः`, `॥`, `U+200D`) in its SentencePiece `character_coverage`.",
            "- `XLM-RoBERTa-base` replaces `U+200D` (ZWJ in Nepali eyelash-ra like `पुर्‍याउने`) with an ASCII space (`99.97%` Dev+ZWJ preservation, `65` `whitespace_split` edits).",
            "- `IndicBERTv2` has `0.00% <unk>`, `100.0%` Devanagari preservation, and **0 Devanagari matra/halant edits** — its `latin_mistranscode`/`whitespace_split` count reflects raw WordPiece `##` prefixes & `/` spacing left on decoded subwords (its `tokenizer.json` has `decoder: null`).",
            "- `NepBERTa`'s `vocab.txt` actually contains 27k+ matra-intact tokens (including `नेपाल`), but the HF repo omits `tokenizer_config.json`, so default `AutoTokenizer.from_pretrained(\"NepBERTa/NepBERTa\")` falls back to `BertTokenizer(do_lower_case=True, strip_accents=None)` (which follows `do_lower_case=True`) — stripping Devanagari vowel matras (`नेपाल` → `नपाल`, 96%+ genuine combining-mark deletions; pass `strip_accents=False` as a workaround).",
            "",
        ]
    )
    md = "\n".join(lines)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "LEADERBOARD.md").write_text(md, encoding="utf-8")
    return md


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible Nepali Legal & Mixed-Script Tokenizer Benchmark")
    parser.add_argument("--registry", type=Path, default=ROOT / "tokenizers.json", help="Path to tokenizers.json")
    parser.add_argument("--only", nargs="*", help="Optional subset of tokenizer IDs to run")
    parser.add_argument("--offline", action="store_true", help="Run 100%% offline using cached tokenizers and bundled synthetic statutory corpus")
    parser.add_argument("--trials", type=int, default=15, help="Number of timed encoding trials for median speed")
    parser.add_argument("--no-charts", action="store_true", help="Skip chart generation")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR, help="Output directory for leaderboard.json and LEADERBOARD.md")
    args = parser.parse_args()

    direct, akshar_pkg_ver = load_akshar()

    # Load bundled slices
    legacy_json = json.loads((CORPUS_DIR / "01_legacy_ttf_legal.json").read_text(encoding="utf-8"))
    legacy_samples = legacy_json["samples"]
    parallel_np_lines = [
        ln.strip() for ln in (CORPUS_DIR / "02_statutory_nepali_unicode.txt").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    mixed_lines = [
        ln.strip() for ln in (CORPUS_DIR / "03_code_mixed_legal_en_bs.txt").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    romanized_lines = [
        ln.strip() for ln in (CORPUS_DIR / "04_romanized_nepali.txt").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    parallel_en_lines = [
        ln.strip() for ln in (CORPUS_DIR / "05_english_legal_parallel.txt").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(parallel_np_lines) == len(parallel_en_lines), "Parallel NP and EN slices must be sentence-aligned!"

    if args.offline:
        statutory_docs = parallel_np_lines
        statutory_source = "bundled synthetic statutory Nepali (16 clauses, --offline)"
        parallel_np_eval = parallel_np_lines
        parallel_en_eval = parallel_en_lines
        parallel_source = "16 bundled literal legal clauses (--offline)"
        parallel_short = "16 Parallel Clauses"
    else:
        statutory_docs, statutory_source = load_hf_statutory_corpus()
        parallel_np_eval, parallel_en_eval, parallel_source, parallel_short = load_hf_parallel_corpus(
            parallel_np_lines, parallel_en_lines
        )

    # Verify akshar multi-font auto-detect accuracy per legacy sample!
    detect_correct = 0
    akshar_legacy_lines: list[str] = []
    for s in legacy_samples:
        det = direct.detect_font(s["raw"])
        if det["font"] == s["expected_font"]:
            detect_correct += 1
        akshar_legacy_lines.append(direct.transcode_mixed(s["raw"]))

    raw_legacy_lines = [s["raw"] for s in legacy_samples]
    akshar_romanized_lines = [direct.romanized_to_devanagari(ln) for ln in romanized_lines]

    # Benchmark ALL 4 akshar pure-Rust stages with warm-up + median over trials
    n_trials = max(args.trials, 5)

    for _ in range(3):
        for s in raw_legacy_lines:
            direct.transcode_mixed(s)
    transcode_times = []
    for _ in range(n_trials):
        t0 = time.perf_counter()
        for s in raw_legacy_lines:
            direct.transcode_mixed(s)
        transcode_times.append((time.perf_counter() - t0) * 1000)
    transcode_ms = statistics.median(transcode_times)

    for _ in range(3):
        for ln in romanized_lines:
            direct.romanized_to_devanagari(ln)
    rom_times = []
    for _ in range(n_trials):
        t0 = time.perf_counter()
        for ln in romanized_lines:
            direct.romanized_to_devanagari(ln)
        rom_times.append((time.perf_counter() - t0) * 1000)
    romanized_ms = statistics.median(rom_times)

    for _ in range(2):
        for doc in statutory_docs:
            direct.lint_unicode_confidence(doc)
    lint_times = []
    conf_scores = []
    for _ in range(n_trials):
        t0 = time.perf_counter()
        scores = [float(direct.lint_unicode_confidence(doc)["score"]) for doc in statutory_docs]
        lint_times.append((time.perf_counter() - t0) * 1000)
        conf_scores = scores
    lint_ms = statistics.median(lint_times)

    for _ in range(3):
        for ln in parallel_np_lines:
            direct.check_nepali_grammar(ln, mode="editorial")
    gram_times = []
    gram_issues = 0
    for _ in range(n_trials):
        t0 = time.perf_counter()
        issues = sum(int(direct.check_nepali_grammar(ln, mode="editorial")["issue_count"]) for ln in parallel_np_lines)
        gram_times.append((time.perf_counter() - t0) * 1000)
        gram_issues = issues
    grammar_ms = statistics.median(gram_times)

    legacy_bytes = sum(len(s.encode("utf-8")) for s in raw_legacy_lines)
    romanized_bytes = sum(len(s.encode("utf-8")) for s in romanized_lines)
    statutory_bytes = sum(len(d.encode("utf-8")) for d in statutory_docs)
    grammar_bytes = sum(len(s.encode("utf-8")) for s in parallel_np_lines)

    # Non-circular audit: score BOTH raw legacy TTF and akshar output against independent expected_unicode!
    expected_legacy_lines = [str(s["expected_unicode"]) for s in legacy_samples]
    raw_legacy_edits = 0
    raw_legacy_tax: dict[str, int] = {k: 0 for k in _TAXONOMY_KEYS}
    akshar_legacy_edits = 0
    akshar_legacy_tax: dict[str, int] = {k: 0 for k in _TAXONOMY_KEYS}
    for exp_ln, raw_ln, clean_ln in zip(expected_legacy_lines, raw_legacy_lines, akshar_legacy_lines):
        raw_err = direct.classify_akshara_errors(exp_ln, raw_ln)
        raw_legacy_edits += int(raw_err["total_edits"])
        for k in _TAXONOMY_KEYS:
            raw_legacy_tax[k] += int(raw_err[k])
        clean_err = direct.classify_akshara_errors(exp_ln, clean_ln)
        akshar_legacy_edits += int(clean_err["total_edits"])
        for k in _TAXONOMY_KEYS:
            akshar_legacy_tax[k] += int(clean_err[k])
    raw_legacy_dom = max(_TAXONOMY_KEYS, key=lambda k: raw_legacy_tax[k]) if raw_legacy_edits else None
    akshar_legacy_dom = max(_TAXONOMY_KEYS, key=lambda k: akshar_legacy_tax[k]) if akshar_legacy_edits else None

    akshar_stats = {
        "package_version": akshar_pkg_ver,
        "build_version": str(direct.version()),
        "has_pdf_support": bool(direct.has_pdf_support()),
        "auto_detect_correct": detect_correct,
        "auto_detect_total": len(legacy_samples),
        "auto_detect_accuracy_pct": round(100.0 * detect_correct / max(len(legacy_samples), 1), 1),
        "raw_legacy_total_edits": raw_legacy_edits,
        "raw_legacy_dominant_kind": raw_legacy_dom,
        "raw_legacy_taxonomy": raw_legacy_tax,
        "akshar_legacy_total_edits": akshar_legacy_edits,
        "akshar_legacy_dominant_kind": akshar_legacy_dom,
        "akshar_legacy_taxonomy": akshar_legacy_tax,
        "legacy_bytes": legacy_bytes,
        "transcode_ms": round(transcode_ms, 3),
        "transcode_mb_per_s": round((legacy_bytes / 1e6) / max(transcode_ms / 1000, 1e-9), 2),
        "romanized_bytes": romanized_bytes,
        "romanized_ms": round(romanized_ms, 3),
        "romanized_mb_per_s": round((romanized_bytes / 1e6) / max(romanized_ms / 1000, 1e-9), 2),
        "statutory_bytes": statutory_bytes,
        "lint_ms": round(lint_ms, 3),
        "lint_mb_per_s": round((statutory_bytes / 1e6) / max(lint_ms / 1000, 1e-9), 2),
        "confidence_score": round(statistics.mean(conf_scores), 4) if conf_scores else 1.0,
        "grammar_bytes": grammar_bytes,
        "grammar_ms": round(grammar_ms, 3),
        "grammar_mb_per_s": round((grammar_bytes / 1e6) / max(grammar_ms / 1000, 1e-9), 2),
        "grammar_issues": gram_issues,
    }

    # Fixed English reference token count (OpenAI o200k_base) for cross-tokenizer monotonic Nepali cost
    o200k_ref = tiktoken.get_encoding("o200k_base")
    ref_en_tokens = sum(len(o200k_ref.encode(ln, disallowed_special=())) for ln in parallel_en_eval)

    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    entries = registry["tokenizers"]
    if args.only:
        wanted = set(args.only)
        entries = [e for e in entries if e["id"] in wanted]

    results: list[TokenizerResult] = []
    skipped: list[dict[str, str]] = []

    akshar_legacy_lw = sum(count_lexical_words(s) for s in akshar_legacy_lines)
    statutory_lw = sum(count_lexical_words(d) for d in statutory_docs)
    parallel_np_lw = sum(count_lexical_words(s) for s in parallel_np_eval)
    parallel_en_lw = sum(count_lexical_words(s) for s in parallel_en_eval)
    mixed_lw = sum(count_lexical_words(s) for s in mixed_lines)
    rom_raw_lw = sum(count_lexical_words(s) for s in romanized_lines)
    rom_ime_lw = sum(count_lexical_words(s) for s in akshar_romanized_lines)

    for entry in entries:
        print(f"Evaluating {entry['label']} ({entry['repo']})...", flush=True)
        try:
            tb = load_backend(entry, offline=args.offline)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {str(exc)[:120]}"
            print(f"  SKIPPED: {msg}", flush=True)
            skipped.append({"id": str(entry["id"]), "repo": str(entry["repo"]), "error": msg})
            continue

        # Per-document encoding across all slices (avoids SentencePiece L2 thrashing & HF max_len warnings)
        raw_legacy_toks = sum(len(tb.encode(s)) for s in raw_legacy_lines)
        akshar_legacy_toks = sum(len(tb.encode(s)) for s in akshar_legacy_lines)
        statutory_toks = sum(len(tb.encode(d)) for d in statutory_docs)
        parallel_np_toks = sum(len(tb.encode(s)) for s in parallel_np_eval)
        parallel_en_toks = sum(len(tb.encode(s)) for s in parallel_en_eval)
        mixed_toks = sum(len(tb.encode(s)) for s in mixed_lines)
        rom_raw_toks = sum(len(tb.encode(s)) for s in romanized_lines)
        rom_ime_toks = sum(len(tb.encode(s)) for s in akshar_romanized_lines)

        # Warm-up + per-doc median & quantile IQR throughput across ALL statutory docs
        for _ in range(2):
            for d in statutory_docs:
                tb.encode(d)
        speeds: list[float] = []
        for _ in range(n_trials):
            t0 = time.perf_counter()
            for d in statutory_docs:
                tb.encode(d)
            dt = max(time.perf_counter() - t0, 1e-9)
            speeds.append((statutory_bytes / 1e6) / dt)
        p50 = statistics.median(speeds)
        q1, _, q3 = statistics.quantiles(speeds, n=4)
        iqr = q3 - q1

        # Structural & round-trip metrics (including akshar 9-category AksharaErrorTaxonomy) across ALL docs!
        (
            matra_pct,
            utf8_pct,
            unk_pct,
            dev_pres_pct,
            rt_pct,
            rt_total_edits,
            rt_dom_kind,
            rt_tax,
        ) = measure_structural_metrics(tb, statutory_docs, direct)

        raw_l_f = raw_legacy_toks / akshar_legacy_lw
        clean_l_f = akshar_legacy_toks / akshar_legacy_lw
        stat_f = statutory_toks / statutory_lw
        par_np_f = parallel_np_toks / parallel_np_lw
        par_en_f = parallel_en_toks / parallel_en_lw
        cross_cost = parallel_np_toks / max(ref_en_tokens, 1)
        self_ratio = None if tb.monolingual_nepali else round(parallel_np_toks / max(parallel_en_toks, 1), 3)
        mix_f = mixed_toks / mixed_lw
        rom_raw_f = rom_raw_toks / rom_raw_lw
        rom_ime_f = rom_ime_toks / rom_ime_lw
        pages_8k = CONTEXT_WINDOW / (WORDS_PER_LEGAL_PAGE * stat_f) if stat_f else 0.0
        bpt = statutory_bytes / max(statutory_toks, 1)
        legacy_red = 100.0 * (1.0 - (akshar_legacy_toks / max(raw_legacy_toks, 1)))

        results.append(
            TokenizerResult(
                id=tb.id,
                label=tb.label,
                repo=tb.repo,
                family=tb.family,
                vocab_size=tb.vocab_size,
                max_seq_len=tb.max_seq_len,
                monolingual_nepali=tb.monolingual_nepali,
                raw_legacy_tok_per_word=round(raw_l_f, 3),
                akshar_legacy_tok_per_word=round(clean_l_f, 3),
                legacy_token_reduction_pct=round(legacy_red, 1),
                hf_statutory_np_tok_per_word=round(stat_f, 3),
                parallel_np_tok_per_word=round(par_np_f, 3),
                parallel_en_tok_per_word=round(par_en_f, 3),
                cross_tokenizer_np_cost=round(cross_cost, 3),
                self_parallel_ratio=self_ratio,
                code_mixed_tok_per_word=round(mix_f, 3),
                romanized_raw_tok_per_word=round(rom_raw_f, 3),
                romanized_ime_tok_per_word=round(rom_ime_f, 3),
                rajpatra_pages_per_8k=round(pages_8k, 2),
                bytes_per_token_np=round(bpt, 2),
                matra_split_pct=round(matra_pct, 2),
                utf8_byte_split_pct=round(utf8_pct, 2),
                unk_rate_pct=round(unk_pct, 2),
                devanagari_preservation_pct=round(dev_pres_pct, 2),
                roundtrip_exact_pct=round(rt_pct, 1),
                akshara_rt_total_edits=rt_total_edits,
                akshara_rt_dominant_kind=rt_dom_kind,
                akshara_rt_taxonomy=rt_tax,
                encode_mb_per_s_p50=round(p50, 2),
                encode_mb_per_s_iqr=round(iqr, 2),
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
        "parallel_clauses": len(parallel_np_eval),
        "ref_en_tokens": ref_en_tokens,
        "trials": n_trials,
        "skipped": skipped,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "akshar": akshar_stats, "results": [asdict(r) for r in results]}
    (args.out_dir / "leaderboard.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md = write_markdown_leaderboard(results, akshar_stats, meta, out_dir=args.out_dir)
    if not args.no_charts and results:
        short_label = "355 Nepal Law QA Docs, Markdown-Stripped" if not args.offline else "Synthetic Legal Slice"
        generate_charts(results, akshar_stats, short_label, parallel_short)

    print("\n" + md)


if __name__ == "__main__":
    main()
