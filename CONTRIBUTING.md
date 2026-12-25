# Contributing a Tokenizer to `nepali-tokenizer-bench`

Submitting a new Nepali, Indic, or multilingual tokenizer takes **one 8-line JSON entry** — no Rust toolchain required.

## 1. Add your tokenizer to `tokenizers.json`

Add an object to the `"tokenizers"` array in `tokenizers.json`:

```json
{
  "id": "my-nepali-tokenizer",
  "label": "My Nepali BPE-64k",
  "repo": "your-org/your-tokenizer-repo",
  "revision": "0123456789abcdef0123456789abcdef01234567",
  "backend": "hf",
  "family": "Your Lab",
  "notes": "Brief description (vocab size, training corpus, license)"
}
```

Supported `"backend"` values:
* `"hf"` — standard Hugging Face `AutoTokenizer` repos (`tokenizer.json` / `vocab.txt`); `"revision"` must pin a 40-char HF commit SHA.
* `"spm"` — repos shipping a raw SentencePiece `.model` file (set both `"revision"` and `"filename": "your_model.model"` so `--offline` works cleanly).
* `"tiktoken"` — OpenAI `tiktoken` encoding names (`o200k_base`, `cl100k_base`).
* Optional fields: `"max_seq_len": 512` (marks encoder-only 512-token models on context charts) and `"monolingual_nepali": true` (marks Nepali-only models whose self-English ratio is not comparable to bilingual LLMs).
* Repositories requiring `trust_remote_code=True` are skipped by default for safety.

## 2. Re-run tests & the benchmark locally (Zero Rust)

```bash
curl -fsSL https://github.com/prasincs/akshar/releases/latest/download/pip-links.html -o /tmp/akshar-links.html
uv run --find-links /tmp/akshar-links.html --with "akshar-native>=0.81.0" --with "akshar-sdk>=0.81.0" bench.py
uv run --find-links /tmp/akshar-links.html --with "akshar-native>=0.81.0" --with "akshar-sdk>=0.81.0" --with pytest --with transformers --with sentencepiece --with tiktoken --with datasets --with protobuf --with huggingface-hub --with matplotlib pytest -q
```

This regenerates:
* `results/leaderboard.json`
* `results/LEADERBOARD.md`
* `charts/nepali_token_tax.{png,svg}`
* `charts/akshar_before_after.{png,svg}`
* `charts/akshara_split_and_speed.{png,svg}`

## 3. Open a Pull Request

Include `tokenizers.json`, updated `results/`, regenerated `charts/`, and the synced leaderboard table in **`README.md`** (verified automatically by `pytest`'s `test_readme_synced_with_leaderboard_json` in CI). Synthetic or public-domain Nepali fixtures only (zero PII).
