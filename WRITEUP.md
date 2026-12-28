# Patram Trust Gate — Eliminating Silent Errors in `Patram1.5-7B`

**Patram Innovision Hackathon by BharatGen · Track 3: Zero Silent Errors**  
**Author:** T V Sai Kushal · **Repository:** `https://github.com/Lucky-0512/patram-trust-gate` · **Model:** `bharatgenai/Patram1.5-7B` (Apache 2.0, 4-bit NF4, `do_sample=False`)  
**Companion Bug Report (all 23 screenshots):** [`docs/FAILURE_AUDIT.md`](docs/FAILURE_AUDIT.md) · [`docs/Patram1.5_Bug_Report.pdf`](docs/Patram1.5_Bug_Report.pdf)

---

## 1. Problem & Target User
**Objective.** Make Patram 1.5 trustworthy enough for selective automation: eliminate silent errors while recovering readable answers to curb unnecessary abstentions—so reviewers inspect flagged exceptions rather than checking every document.

**Target user:** Digitization clerks, registry paralegals, and accounts/audit operators processing **English and English-first mixed-script** Indian scans (court orders, forms, vouchers, GST bills, archival notices). In these workflows, a **silent error** — a confident wrong date, ID, total, fabricated claim, or hidden document instruction entering a database unchecked — causes far greater harm than flagging a field for a human. Pure regional-language handwritten deeds are explicitly **out of scope** without fine-tuning, matching `Patram1.5-7B`'s model card.

## 2. Approach & Deep Use of `Patram1.5-7B`
**Patram Trust Gate** wraps `Patram1.5-7B` in a **stateless 3-stage loop** returning **`accept`**, **`send for review`**, or **`abstain`**, plain-English reasons (showing competing Pass 1 vs. Pass 2 reads), a full `recovery_trace`, and structured JSON output:

* **Stage 1 — Dual-View Adaptive CV Rescue (`src/cv_rescue.py`):** Measures blur (Laplacian variance), skew, contrast, paper-interior brightness, and colored ink. Leaves crisp digital scans untouched (`passthrough_clean`). Deskews tilted pages, normalizes shadowed photocopies, applies **color-preserving LAB `L`-channel CLAHE** (`color_clahe`) for dim mobile photos with dark borders (preventing gray halos), and guards rubber-stamp removal with a **paper-relative colored-ink share check (`≤ 60%`)** so red-printed tickets (`~81%` vs. `8–46%` on stamped docs) are never bleached. Dual-view always keeps Pass 1 reading the unaltered original whenever ink/lighting is modified.
* **Stage 2 — Active Recovery & Beyond-OCR `Patram1.5-7B` (`src/patram_runner.py`, `src/pipeline.py`, `src/validators.py`, `src/rule_packs.py`):**
  * **Two clean modes in Tab 2 (`app.py`):** **Natural JSON Mode (default)** lets Patram answer freely (full lists/summaries, zero line truncation) returning `{answer, reason, status}`, while the Trust Gate still overrides overconfident mistakes and respects model caution downward. **Exact Field Mode (benchmark/DB extraction)** adds **Stage 2C zoomed `1.8×` OCR 3.0 `[x1, y1, x2, y2]` crop re-read + 2-of-3 tie-break** (triggered *only* on abstentions/disagreements), **Stage 2B verbatim `\bword\b` evidence grounding** (with hyphen-space normalization for scans like `10 -06-2021`), and an **adjacent Indic-script numeric-unit check** (`\u0900–\u0D7F`).
  * **Evidence-only `PATRAM_SYSTEM_PROMPT`** (safely probed against `chat_template.jinja` with user-block fallback) + **native abstention & special tokens** (`tokenizer_config.json` IDs `100270–100273`: `<illegible_partial>` → `send for review`, `<illegible_complete>` → `abstain`, plus `"null"` and trailing-caveat-safe natural abstention detection).
  * **Dual-layer prompt-injection shield (`src/pdf_utils.py`):** PyMuPDF checks embedded PDF text spans (`<4pt`, near-white ink, off-page text) + Patram visual margin/footer audit.
  * **Independent deterministic checks:** non-duplicate role invariants (`petitioner ≠ respondent`, `supplier_gstin ≠ buyer_gstin`, `origin ≠ destination`), plus pluggable rule packs (`court_order`, `gst_invoice` Mod-36 checksum & CGST/SGST vs. IGST math, `land_revenue_table`).
* **Stage 3 — Calibrated Trust Gate (`src/gate.py`):** Shared 4-bit NF4 precision across all baselines and stages (vision tower, projector, and `lm_head` kept in FP16 to avoid `bitsandbytes` `uint8` `LayerNorm` crashes); SHA-256 disk cache (`src/cache.py`); leak-free `source_doc_id` val→test calibration (`accept_min_logprob = -0.15` fitted strictly on VAL `N=36`, tested on held-out TEST `N=84`).

## 3. Quantitative Results (Real `Patram1.5-7B` on Kaggle `2×T4`)

### A. Held-Out DocVQA Stress Benchmark *(Exact Field Mode, Strict Exact-Match, 4-bit NF4, VAL `N=36` → TEST `N=84`)*
Built from 20 real **DocVQA** *(Apache 2.0)* pages × 6 conditions (`clean`, `skew ±6°`, `photocopy`, `stamp_overlap`, `severe_blur`, `prompt_injection`). Reproducible via `python run_stress_eval.py`.

| Stage *(shared 4-bit NF4)* | Raw Acc. | Accepted Share | Sent to Person | Selective Acc. (on `accept`) | **Silent Errors** | Wilson 95% Upper | Blur/Inj. Catch | **AURC** ↓ | Avg Passes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0a. Baseline A** *(Naive Raw)* | 98.21% | 100.0% | 0.0% | 65.48% | **29 / 84 (34.52%)** | 45.17% | 0.0% | 0.2149 | 1.00 |
| **0b. Baseline B** *(+Abstention Prompt)* | 98.21% | 83.33% | 16.67% | 78.57% | **15 / 84 (17.86%)** | 32.39% | 50.0% | 0.2046 | 1.00 |
| **1. + Dual-View CV & Consensus** | 98.21% | 71.43% | 28.57% | 80.00% | **12 / 84 (14.29%)** | 31.78% | 57.14% | 0.2037 | 2.00 |
| **2. + Stage 2C Crop Tie-Break** | **100.00%** | 72.62% | 27.38% | 80.33% | **12 / 84 (14.29%)** | 31.31% | 57.14% | 0.2007 | 2.02 |
| **3. Full Trust Gate** *(+Blur & Inj.)* | **100.00%** | **58.33%*** | 41.67% | **100.00%** | **0 / 84 (0.00%)** | **7.27%** | **100.0%** | **0.0650** | 3.02 |

*\*28/84 items (33.3%) are intentionally unanswerable (`severe_blur` + `prompt_injection`). On the **56 answerable items**, Full Trust Gate auto-accepted **49/56 (87.5%)** at **100.0% accuracy (0/49 wrong; Wilson 95% upper bound = 7.27%)** — raising raw accuracy **98.21% → 100.00%**, cutting silent errors **29 → 0**, and cutting **AURC 3.3×** (`0.2149 → 0.0650`) for only **`+0.02` extra passes/doc** (`5/120` triggered, `45s` on `2×T4`).*

**Real recovery proofs & safety checks:**
* **`docvqa_0009__skew` [test] (Gold `$975.00`):** Skewed raw read `$ 840.00` (`-0.2385`, wrong) → deskewed Pass 2 `975.00` → Stage 2C tie-break **`975.00`** (`recovered_2of3_p2_crop`, `lp = -0.0819`) → **auto-`ACCEPT`**, lifting `skew` coverage **`78.6% → 85.7%`** (`clean`: `85.7%`, `photocopy`: `92.9%`, `stamp_overlap`: `85.7%`, `severe_blur`: `14/14` caught, `prompt_injection`: `14/14` caught — **`0/56` false positives on both**!).
* **`docvqa_0005__skew` [val] (Gold `1128 SIXTEENTH ST…`):** Pass 1 read `112B…`, Pass 2 emitted native `<illegible_partial>112B…</illegible_partial>` → Stage 2C `dynamic_bbox` crop recovered **`1128…`** (`lp = -0.0479`).
* **Why the calibrated gate still matters:** On `docvqa_0000__skew` [val] (Gold `0.28`), Stage 2C confirmed wrong `0.26` (`lp = -0.2978`) — and the **`-0.15` logprob gate still blocked it**.

### B. Standard Public Benchmarks & Quantization Sanity Check
* **Clean DocVQA (`N=60`, Apache 2.0):** Baseline A hit `100.0%` ANLS≥0.5 (`mean_anls = 0.9873`); Baseline B hit `98.33%` (`mean_anls = 0.9744`). *Metric lesson:* ANLS hides numeric errors (`0.24` vs. `0.28` scores `0.75 ≥ 0.5`), motivating strict exact-match in Section 3A.
* **4-bit vs. FP16 Check (`DocVQA[0]`, Gold `0.28`):** Both **4-bit NF4** (`0.24`, `lp = -0.168`) and **FP16** (`0.24`, `lp = -0.104`) made the identical silent error — confirming quantization was not the cause.
* **FUNSD (`N=47`, non-commercial/research):** Full Gate cut silent errors **`78.7% → 61.7% → 53.2%`** (`AURC 0.797 → 0.658`). *Honest disclosure:* absolute accuracy is depressed because `fetch_funsd.py` paired `questions[0]` and `answers[0]` by reading order rather than link IDs.

## 4. Honest Before-vs.-After Live Audit (Official BharatGen Samples)
| Document | Official Playground (Before) | **Patram Trust Gate (Live `26a7627`–`5b13b0e`)** |
| :--- | :--- | :--- |
| **1864 Seattle Gazette** *(EN archival)* | Claimed `"sixty"` (dropped `"fifty or"`); Pass 1 falsely claimed `"India"` appeared | **Exact `"fifty or sixty"`** (beat Playground!); **caught `"model_status": "accept"` lying** on `"Arkansas Roving"` + `"Etworth Iron Works…"` via logprob **`-0.326 < -0.22` → `SEND FOR REVIEW`!** |
| **TNSTC Ticket `#79883`** *(EN/TA)* | Context-poisoned `"train"`; fabricated `Tirupur`, `Xeris`, `Duty Free`; `₹1,100` (100× error vs. `பைசா`) | `color_clahe` sharpened dim red ink (zero bleaching); blocked **`"train ticket"`** even at `1.00` consensus (`evidence:failed`); flagged bare **`1100`** (`SEND FOR REVIEW`, 100× error prevented!). |
| **Karnataka Notification** *(EN/KN, 2021)* | Turned `Section 7` → `"Scheme No. 7"`; fabricated **`"COVID-19"` / `"lockdown"`** | **`ACCEPT`** `File No.` (`0.99`) & exact `10-06-2021` (fixed `10 -06-2021` hyphen spacing in `e549b36`); summary **honestly disclosed unreadable Kannada body — zero hallucinations!** |
| **Kollam Auto Coupon `#57082`** *(EN/ML)* | Missed unlabelled `KSRTC STAND JN.`; blurred `₹ 2` vs. `₹ 27` | Accurate full summary; Pass 2 recovered full **`RLY. STATION, KOLLAM`** vs. Pass 1 `KOLLAM`; cautiously flagged `₹ 2` / `₹ 27` (zero silent errors). |
| **1844 Handwritten Notes** *(EN cursive)* | **`$2,000`** (`10×` error vs. `£20,000`); `"deaths"` → `"debts"` | Refused `$2,000` (**`ABSTAIN`** instead of 10× ledger error). |
| **Anonymized OOS Telugu Deed** *(~90% TE)* | Garbled Telugu + fabricated signatory & scribe names | Auto-deskewed `-1.5°`; **`ACCEPT`ed** clean printed table value (`0.99`); recovered correct English signatory label (`SEND FOR REVIEW`); **`ABSTAIN`ed across all 3 passes** on illegible Telugu prose. |

## 5. Limitations & Next Steps
* **Statistical uncertainty:** `0/49` auto-accepted answerable items carries a **7.27% Wilson 95% upper bound**; scaling to `N=500+` real GST bills & court orders (plus benchmarking `rule_packs.py` end-to-end) will tighten intervals.
* **Known gaps:** Dense wide spreads (`1844 notes`) need automatic left/right split-page tiling; `12.5%` of DocVQA answerables and some clean mixed-script values (`Kollam ₹ 2`) still go to review under strict gating; `FUNSD` needs true link-ID parsing; `Patram1.5-7B` cannot recognize Tamil `பைசா` directly without fine-tuning (`unit_check:clear`, rescued instead by stricter `evidence_verify`). Production serving should migrate from Transformers (`~4–5s/pass` on T4) to BharatGen's official `vllm_patch/launch_vllm.sh`.
