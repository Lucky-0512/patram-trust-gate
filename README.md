# Patram Trust Gate — Track 3: Zero Silent Errors

**Recover First → Verify Second → Gate Last.**

A **recovery-first reliability layer** built around **BharatGen's `Patram1.5-7B`** (Apache 2.0) — designed not merely to dump uncertain fields onto a human, but to **maximize genuine, verified auto-acceptance (cutting false abstentions)** while keeping **silent errors at zero**.

---

## Headline Results (Real `Patram1.5-7B`, 4-bit NF4 on Kaggle `2×T4`)

Held-out **DocVQA** *(Apache 2.0)* Stress Benchmark (`N=84` test = 14 docs × 6 conditions; threshold `accept_min_logprob = -0.15` calibrated strictly on separate `VAL N=36`, strict exact-match on numbers, same 4-bit precision across every stage):

| Stage *(shared 4-bit NF4)* | Accepted Share | Sent to Person | Selective Acc. (on `accept`) | Silent Errors | Silent Error Rate | Wilson 95% Upper | Blur/Inj. Catch | AURC ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0a. Baseline A** *(Naive Raw)* | 100.0% | 0.0% | 65.48% | **29 / 84** | **34.52%** | 45.17% | 0.0% | 0.2149 |
| **0b. Baseline B** *(+Abstention Prompt)* | 83.33% | 16.67% | 78.57% | **15 / 84** | **17.86%** | 32.39% | 50.0% | 0.2046 |
| **1. + Dual-View CV & Consensus** | 71.43% | 28.57% | 80.00% | **12 / 84** | **14.29%** | 31.78% | 57.14% | 0.2037 |
| **2. + Stage 2C Crop Tie-Break** | 72.62% | 27.38% | 80.33% | **12 / 84** | **14.29%** | 31.31% | 57.14% | 0.2007 |
| **3. Full Trust Gate** *(+Blur & Inj.)* | **58.33%*** | 41.67% | **100.00%** | **0 / 84** | **0.00%** | **7.27%** | **100.0%** | **0.0650** |

*\*28/84 items (33.3%) are intentionally unanswerable (`severe_blur` + `prompt_injection`). On the **56 answerable items**, Full Trust Gate auto-accepted **49/56 (87.5%)** at **100.0% accuracy (0/49 wrong; Wilson 95% upper bound = 7.27%)** — raising raw accuracy **`98.21% → 100.00%`**, cutting silent errors **`29 → 0`**, and cutting **AURC 3.3×** (`0.2149 → 0.0650`) for only **`+0.02` extra passes/doc** (`5/120` triggered, `45s` on `2×T4`). See [`WRITEUP.md`](WRITEUP.md) and [`outputs/results/stress/`](outputs/results/stress/).*

- **Real Stage 2C recoveries (zero hardcoding):**
  - `docvqa_0009__skew` (test, Gold `$975.00`): naive `$ 840.00` → deskewed `975.00` → Stage 2C tie-break **`975.00`** (`recovered_2of3_p2_crop`, `lp = -0.0819`) → **auto-`ACCEPT`** (`skew` coverage **`78.6% → 85.7%`**).
  - `docvqa_0005__skew` (val, Gold `1128 SIXTEENTH ST…`): Pass 1 `112B…` + native `<illegible_partial>` → Stage 2C `dynamic_bbox` zoomed crop recovered **`1128…`** (`lp = -0.0479`).

---

## Primary User, Process & Scope (Honest Boundaries)
- **Primary Indian user:** **Digitization clerks, registry paralegals, and accounts/audit operators** processing **English and English-first mixed-script scans** (court orders, forms, vouchers, GST bills) where a single silent error in a date, ID, total, or disposal outcome corrupts an official record.
- **Explicit out-of-scope note:** Per the `Patram1.5-7B` model card (**English and pages mixing English with another language**), **pure regional-language handwritten land records** are *not* claimed as solved without fine-tuning.

---

## Architecture (`Recover First → Verify Second → Gate Last`)

1. **Stage 1 — Dual-View Adaptive CV Pre-Read Rescue (`src/cv_rescue.py`)**
   - Measures sharpness (Laplacian variance), skew angle, contrast, and red/blue stamp ink ratio.
   - **Never degrades clean scans**; lifts dim mobile photos via **color-preserving LAB `L`-channel CLAHE** (`color_clahe`), and uses a **paper-relative colored-ink share guard (`≤ 60%`)** so single-color red/blue-printed tickets (e.g., TNSTC `#79883`) are never bleached like rubber stamps.
   - When `stamp_suppress`, `illumination_clahe`, or `color_clahe` runs, **Pass 1 reads the unaltered original and Pass 2 reads the rescued copy** so ink is never silently lost.
2. **Stage 2 — Active Recovery & Verification (`src/patram_runner.py`, `src/pipeline.py`, `src/validators.py`, `src/pdf_utils.py`, `src/rule_packs.py`)**
   - **Natural JSON Mode (Tab 2 default) + Exact Field Mode (optional / benchmark):** Natural Mode lets Patram reply freely (lists, headings, summaries — zero truncation) returning `{answer, reason, status}` JSON while the Trust Gate still overrides overconfident mistakes and respects model caution downward. Exact Field Mode runs short-span extraction, **Stage 2C dynamic OCR 3.0 `[x1, y1, x2, y2]` zoomed `1.8×` crop tie-break**, **Stage 2B verbatim `\bword\b` evidence grounding** (hyphen-space safe), and an **adjacent Indic-script numeric-unit check**.
   - **Evidence-only `PATRAM_SYSTEM_PROMPT`** (safely probed against `chat_template.jinja`) + native abstention (`ABSTAIN`, `"null"`, 3-category explanations with trailing-caveat protection, and native tokens `<illegible_partial>` → `send for review` / `<illegible_complete>` → `abstain`) + defensive typo repair (`normalize_query_typos`).
   - **Dual-Layer Prompt-Injection Shield:** PyMuPDF hidden PDF text-layer scan (`<4pt`, near-white ink, off-page text) **plus** Patram 1.5 visual margin/footer audit (`14/14` caught, `0/56` false positives).
   - **Independent Deterministic Rules:** Exact-token `\bword\b` verbatim evidence grounding, Indic-script numeric-unit risk guard (`\u0900–\u0D7F`), non-duplicate role invariants (`petitioner ≠ respondent`, `supplier_gstin ≠ buyer_gstin`, `origin ≠ destination`), plus pluggable rule packs (`court_order`, `gst_invoice`, `land_revenue_table`, `general`).
   - **Full Multi-Page PDF Scanning (`process_court_pdf`):** scans every page (up to `max_pages`, explicitly flagging truncation), tracks `source_page`, and escalates cross-page conflicts.
   - **SHA-256 Disk Cache (`src/cache.py`):** instant rule/threshold iteration (use `--no-cache` for fresh reproduction).
3. **Stage 3 — Calibrated Trust Gate (`src/gate.py`)**
   - Leak-free `source_doc_id` val → test calibration returning **`accept`** | **`send for review`** | **`abstain`**, trust score, plain-English reason, and full `recovery_trace`.

---

## Reproducible Evaluation

```bash
pip install -r requirements.txt

# 1. Fetch public DocVQA slice (Apache 2.0)
python -m src.fetch_docvqa --max-items 60 --output-dir data/docvqa

# 2. Full reproducible stress benchmark (all 120 items + Stage 2C -> held-out N=84 charts/CSVs)
python run_stress_eval.py --precision 4bit --results-dir outputs/results/stress

# Fast delta mode (~1 min on 2xT4): reuse saved baseline reads & run ONLY Stage 2C triggers
python run_stress_eval.py --precision 4bit --reuse-raw outputs/results/stress/raw_stress_records.json

# Optional: clean DocVQA + FUNSD + Court Order suite
python run_eval.py --backend hf --precision 4bit --max-docs 20 --results-dir outputs/results
```

**Kaggle `2 × T4` GPU users:** Open [`notebooks/kaggle_2xT4_run.ipynb`](notebooks/kaggle_2xT4_run.ipynb). Loads `bharatgenai/Patram1.5-7B` in **4-bit NF4 (`torch_dtype=torch.float16`)**, keeping vision tower, projector, and `lm_head` in FP16 to prevent `bitsandbytes` `uint8` `LayerNorm` crashes.

---

## Live Demo Workbench (Gradio)
```bash
python app.py --backend hf --share    # On GPU / Kaggle
python app.py --backend mock          # Local CPU UI preview
```

---

## Data & Licenses
- **Model:** `bharatgenai/Patram1.5-7B` — **Apache 2.0**.
- **DocVQA:** `lmms-lab/DocVQA` — **Apache 2.0** (evaluation only, never training).
- **FUNSD:** `nielsr/funsd` — **Non-commercial / research use only** (evaluation only; absolute score caveat disclosed in [`WRITEUP.md`](WRITEUP.md)).
- **Court Orders (optional):** AWS Open Data `indian-supreme-court-judgments`. **No real Aadhaar, PAN, bank, or medical records used.**
- **Full write-up & failure audit:** [`WRITEUP.md`](WRITEUP.md) · [`docs/FAILURE_AUDIT.md`](docs/FAILURE_AUDIT.md) · [`docs/Patram1.5_Bug_Report.pdf`](docs/Patram1.5_Bug_Report.pdf) *(visual 2-page evidence appendix)*.
