"""Unit tests for nepali-tokenizer-bench metric math, Markdown stripping, & akshar multi-font auto-detect."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import bench  # noqa: E402


def test_lexical_word_count_handles_danda_dates_decimals_hyphens_and_contractions() -> None:
    # Space-separated Nepali danda (`।`) must NOT inflate word count
    assert bench.count_lexical_words("नेपाल सरकारको निर्णय लागु हुनेछ ।") == 5
    assert bench.count_lexical_words("नेपाल सरकारको निर्णय लागु हुनेछ") == 5
    # Decimals, dates, hyphenated terms, and English contractions must each stay 1 lexical word
    assert bench.count_lexical_words("CAR >= 8.50% on 2081/04/15") == 4
    assert bench.count_lexical_words("२०८१/०४/१५ thirty-five owner's 079-WO-1024") == 4


def test_strip_markdown_removes_llm_formatting() -> None:
    md = "## शीर्षक\n\n- **मुलुकी संहिता**, `२०७४` अनुसार लागु हुनेछ ।"
    cleaned = bench.strip_markdown(md)
    assert "##" not in cleaned
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert not cleaned.splitlines()[1].startswith("-")
    assert "मुलुकी संहिता, २०७४ अनुसार लागु हुनेछ ।" in cleaned


def test_devanagari_char_preservation_catches_matra_and_zwj_loss() -> None:
    orig = "नेपाल सरकारको निर्णय अनुसार मिति २०८१/०४/१५ देखि यो नियमावली लागु हुनेछ ।"
    # Harmless WordPiece spacing preserves 100% of Devanagari chars
    wp_spaced = "नेपाल सरकारको निर्णय अनुसार मिति २० ##८ ##१ / ०४ / १५ देखि यो नियमावली लागु हुनेछ ।"
    assert bench.devanagari_char_preservation(orig, wp_spaced) == 100.0

    # NepBERTa strip_accents=True drops combining vowel matras (`े`, `ु`, `्`), preserving ~80%
    stripped = "नपाल सरकारको निरणय अनसार मिति २०८१ ०४ १५ दखि यो नियमावली लाग हनछ ।"
    pres = bench.devanagari_char_preservation(orig, stripped)
    assert 60.0 < pres < 90.0, f"Expected matra loss to preserve 60..90%, got {pres}"

    # XLM-RoBERTa replacing U+200D ZWJ with space in eyelash-ra (`पुर्‍याउने`) drops below 100%
    zwj_word = "पुर्\u200dयाउने"
    zwj_broken = "पुर् याउने"
    assert bench.devanagari_char_preservation(zwj_word, zwj_broken) < 100.0


def test_combining_mark_classifier() -> None:
    for ch in ("ा", "ि", "ी", "ु", "ू", "े", "ै", "ो", "ौ", "्", "ं", "ँ", "ः"):
        assert bench.is_devanagari_combining_mark(ch), f"Missed combining mark {ch!r}"
    for ch in ("क", "ने"[0], "अ", "०", "।", "A"):
        assert not bench.is_devanagari_combining_mark(ch), f"False positive {ch!r}"


def test_parallel_corpora_are_sentence_aligned() -> None:
    np_lines = [
        ln.strip()
        for ln in (ROOT / "corpus/02_statutory_nepali_unicode.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    en_lines = [
        ln.strip()
        for ln in (ROOT / "corpus/05_english_legal_parallel.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(np_lines) == len(en_lines) >= 16


def test_legacy_corpus_multi_font_and_pua_auto_detect() -> None:
    direct, _ = bench.load_akshar()
    data = json.loads((ROOT / "corpus/01_legacy_ttf_legal.json").read_text(encoding="utf-8"))
    fonts_seen = set()
    pua_count = 0
    for s in data["samples"]:
        assert s.get("expected_unicode"), f"{s['id']} missing independent expected_unicode ground truth"
        if any("\uf000" <= ch <= "\uf0ff" for ch in s["raw"]):
            pua_count += 1
        det = direct.detect_font(s["raw"])
        assert det["font"] == s["expected_font"], f"{s['id']}: got {det}, expected {s['expected_font']}"
        out = direct.transcode_mixed(s["raw"])
        err = direct.classify_akshara_errors(s["expected_unicode"], out)
        assert err["total_edits"] == 0, (
            f"{s['id']} post-akshar mismatch vs ground truth: {err} ({out!r} vs {s['expected_unicode']!r})"
        )
        fonts_seen.add(det["font"])
    assert {"preeti", "fontasy_himali_tt", "pcs_nepali"}.issubset(fonts_seen)
    assert pua_count >= 2, "Expected at least 2 PUA U+F0xx legacy samples"


def test_akshar_error_classifier_diagnoses_matra_zwj_and_preeti() -> None:
    direct, _ = bench.load_akshar()
    assert direct.has_pdf_support()
    # Exact match -> zero edits
    exact = direct.classify_akshara_errors("नेपाल सरकार", "नेपाल सरकार")
    assert exact["total_edits"] == 0 and exact["dominant_kind"] is None
    # NepBERTa matra stripping -> matra_order dominant
    nb = direct.classify_akshara_errors("नेपाल सरकारको निर्णय अनुसार", "नपाल सरकारको निरणय अनसार")
    assert nb["total_edits"] > 0 and nb["dominant_kind"] == "matra_order", nb
    # XLM-R ZWJ -> space -> whitespace_split dominant
    xlmr = direct.classify_akshara_errors("पुर्\u200dयाउने", "पुर् याउने")
    assert xlmr["total_edits"] == 1 and xlmr["dominant_kind"] == "whitespace_split", xlmr
    # Raw Preeti -> latin_mistranscode dominant
    preeti = direct.classify_akshara_errors("नेपाल सरकार", "g]kfn ;/sf/")
    assert preeti["total_edits"] > 0 and preeti["dominant_kind"] == "latin_mistranscode", preeti


def test_tokenizers_registry_schema_and_pinned_revisions() -> None:
    reg = json.loads((ROOT / "tokenizers.json").read_text(encoding="utf-8"))
    seen_ids = set()
    for entry in reg["tokenizers"]:
        assert entry["id"] not in seen_ids, f"Duplicate id {entry['id']}"
        seen_ids.add(entry["id"])
        assert entry["backend"] in ("hf", "spm", "tiktoken")
        if entry["backend"] in ("hf", "spm"):
            rev = entry.get("revision", "")
            assert len(rev) == 40 and all(c in "0123456789abcdef" for c in rev), (
                f"{entry['id']} must pin a 40-char HF commit SHA revision"
            )
        if entry["backend"] == "spm":
            assert entry.get("filename"), f"SPM entry {entry['id']} must pin filename"


def test_readme_synced_with_leaderboard_json() -> None:
    lb_path = ROOT / "results/leaderboard.json"
    if not lb_path.exists():
        return
    lb = json.loads(lb_path.read_text(encoding="utf-8"))
    reg = json.loads((ROOT / "tokenizers.json").read_text(encoding="utf-8"))
    assert len(lb["results"]) == len(reg["tokenizers"]), (
        f"leaderboard.json has {len(lb['results'])} rows, tokenizers.json has {len(reg['tokenizers'])}"
    )
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for row in lb["results"]:
        matches = [ln for ln in readme.splitlines() if ln.startswith(f"| **{row['label']}") and ln.endswith("|")]
        assert len(matches) == 1, f"Expected exactly 1 README row for {row['label']}, found {len(matches)}"
        line = matches[0]
        for expected in (
            f"**{row['hf_statutory_np_tok_per_word']:.2f}**",
            f"**{row['cross_tokenizer_np_cost']:.2f}×**",
            f"{row['encode_mb_per_s_p50']:.1f} MB/s",
        ):
            assert expected in line, f"Stale value in README row for {row['label']}: expected {expected} in {line}"
