# Patram Trust Gate — Track 3: Zero Silent Errors

**Recover First → Verify Second → Gate Last.**

A **reliability and accuracy-enhancement layer** built around **BharatGen's `Patram1.5-7B`** (Apache 2.0) using **OCR 3.0 prompts, layout-aware element parsing, and native abstention**.

---

## Primary User, Process & Scope (Honest Boundaries)
- **Primary Indian user & process:** **Digitization operators, clerks, and legal-aid paralegals** processing **English and mixed-English scanned administrative, judicial, and archival orders** (e.g., 1955–1995 archival filings, stamps, faded carbon scans, and dense tables) where a single silent error in a date, ID, total, or disposal outcome corrupts an official record.
- **Generalization proof (not diluting the user):** Same core Trust Gate engine evaluated fairly against **both** raw naive Patram **and** abstention-prompted Patram (at the **exact same precision**) on **DocVQA** *(Apache 2.0)* and **FUNSD** *(non-commercial/research)*, plus pluggable rule packs (`court_order`, `gst_invoice`, `land_revenue_table`, `general`).
- **Explicit out-of-scope note:** Per the `Patram1.5-7B` model card (**English and pages mixing English with another language**), **pure regional-language handwritten land records** are *not* claimed as solved without task-specific fine-tuning.

---

## Architecture

1. **Stage 1 — Adaptive CV Pre-Read Rescue (`src/cv_rescue.py`)**
   - Measures sharpness (Laplacian variance), skew angle, contrast, and red/blue stamp ink ratio.
   - **Never degrades clean scans**; selectively applies deskew, illumination normalization (CLAHE), mild sharpening, and HSV red/blue rubber-stamp suppression.
2. **Stage 2 — Active Accuracy Enhancement (`src/patram_runner.py`, `src/pipeline.py`, `src/validators.py`, `src/pdf_utils.py`, `src/cache.py`)**
   - **Pass 1:** OCR 3.0 prompt-controlled JSON extraction + native `ABSTAIN` signal + token log-probability confidence.
   - **Adaptive Fast-Path (optional):** skips Pass 2 on clean, high-confidence, rule-passing pages to save GPU passes; benchmarked directly against Always-Verify mode.
   - **Pass 2:** Cross-format dual-prompt consensus (numbered visual QA).
   - **Dynamic OCR 3.0 Bounding-Box Crop Re-Read:** locates the doubtful field's `[x1, y1, x2, y2]` box first (with safe band fallback), crops at higher resolution, and suppresses red/blue stamps when overlapping.
   - **Full Multi-Page PDF Scanning (`process_court_pdf`):** scans every page (up to configurable `max_pages`, explicitly noting truncation instead of silently dropping pages), tracks `source_page` per field, and escalates **cross-page conflicts** to `send for review`.
   - **Dual-Layer Prompt-Injection Shield:** PyMuPDF scans raw embedded PDF text spans (`<4pt` tiny font, near-white ink, off-page text) **plus** Patram 1.5 visual margin/footer audit.
   - **Deterministic Legal Validators:** CNR/Indian Case No. regex + year cross-check, valid judicial date parsing, petitioner/respondent vs. case title consistency, disposal taxonomy check, and bench sanity check.
   - **SHA-256 Disk Cache (`outputs/cache/`):** caches raw model generations so rule/threshold tuning runs in seconds (use `--no-cache` for a fresh judge reproduction run).
3. **Stage 3 — Calibrated Trust Gate (`src/gate.py` + `run_eval.py`)**
   - Leak-free `source_doc_id` validation → held-out test threshold calibration (`calibrated_thresholds.json`).
   - Outputs every field with exact status: **`accept`** | **`send for review`** | **`abstain`**, `source_page`, trust score, plain-English reason, and full `recovery_trace`.

---

## Reproducible Evaluation (One Script)

```bash
pip install -r requirements.txt

# 1. Fetch REAL Supreme Court orders + official metadata from AWS Open Data (public, unsigned)
python -m src.fetch_sc_data --years 2024 2023 2005 1995 --max-per-year 10 --output-dir data/court_orders

# 2. Fetch public DocVQA slice (Apache 2.0)
python -m src.fetch_docvqa --max-items 60 --output-dir data/docvqa

# 3. Run ALL 5 ablation stages + stress tests + DocVQA + generate charts
python run_eval.py --backend hf --precision 4bit --max-docs 20 --results-dir outputs/results
```

**Kaggle `2 × T4` GPU users:** Open [`notebooks/kaggle_2xT4_run.ipynb`](notebooks/kaggle_2xT4_run.ipynb). Because Turing T4 lacks native BF16 tensor cores, `patram_runner.py` automatically loads **`bharatgenai/Patram1.5-7B`** in **4-bit NF4 (`bnb_4bit_compute_dtype=torch.float16`)**, fitting in ~6 GB VRAM per GPU.

**Generated artifacts (`outputs/results/`):**
- `ablation_summary.json` & `ablation_summary.csv`
- `coverage_vs_accuracy.png` (Baseline vs. Full Trust Gate)
- `ablation_bars.png` (Raw Accuracy vs. Selective Accuracy vs. Silent Error Rate)

### Local CPU Smoke Test (No GPU Needed)
```bash
python -m src.fetch_sc_data --synthetic-smoke 4 --output-dir data/smoke_orders
python run_eval.py --backend mock --manifest data/smoke_orders/manifest.json --stress-dir data/smoke_stress --max-docs 4 --results-dir outputs/smoke_results
```

---

## Live Demo Workbench (Gradio)
```bash
python app.py --backend hf --share    # On GPU / Kaggle
python app.py --backend mock          # Local CPU UI preview
```

---

## Stress-Test Conditions (`src/stress_test.py`)
`clean` · `skew` (±5°) · `blur` · `photocopy` (uneven shadow + noise) · `stamp_overlap` (red/blue court seal) · `handwriting_note` (margin ink note) · `prompt_injection` (faint footer override command — expects blocked/abstain) · `severe_blur` (expects `abstain`).

---

## Data & Licenses
- **Model:** `bharatgenai/Patram1.5-7B` — **Apache 2.0**.
- **Court Orders (1955–1995 archival + 2024 control):** AWS Open Data `indian-supreme-court-judgments` (public Indian Supreme Court judgments & metadata maintained by Dattam Labs). **No private PII, Aadhaar, PAN, bank, or medical records used.**
- **Public Benchmark 1 — DocVQA:** `lmms-lab/DocVQA` on Hugging Face — **Apache 2.0** (validation slice used strictly for evaluation, never training).
- **Public Benchmark 2 — FUNSD:** `nielsr/funsd` on Hugging Face — **Non-commercial / research use only** (derived from RVL-CDIP; test split used strictly for evaluation, never training).
- **Historical Indian Land Revenue / Gazetteer Scans (optional):** Public Internet Archive / Digital Library of India volumes (`src/fetch_ia_archive.py`).
- **Pluggable Domain Rule Packs (`src/rule_packs.py`):** `court_order`, `gst_invoice` (GSTIN Mod-36 checksum + CGST/SGST vs. IGST + arithmetic), `land_revenue_table` (words-vs-digits + row sums + area unit conversions), and `general`.
- **Important Honesty Note on Failures:** Signatures are checked for *presence/visibility only* (not forensic authenticity). Multi-page orders cap at `max_pages` (explicitly flagging truncation rather than silently dropping pages). Documented per-condition failures will be recorded in the 2-page write-up after the Kaggle `2×T4` run.
