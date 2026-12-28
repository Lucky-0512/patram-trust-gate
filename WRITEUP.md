# Patram Trust Gate — Eliminating Silent Errors in `Patram1.5-7B`

**Patram Innovision Hackathon by BharatGen · Track 3: Zero Silent Errors**  
**Repository:** `https://github.com/Lucky-0512/patram-trust-gate` · **Model:** `bharatgenai/Patram1.5-7B` (Apache 2.0, 4-bit NF4, `do_sample=False`)

---

## 1. Problem & Target User
**Target user:** Digitization clerks, registry paralegals, and accounts/audit operators processing **English and English-first mixed-script** scans in India (court orders, forms, vouchers, GST bills). In these workflows, a **silent error** — a confident wrong date, ID, total, or hidden document command slipping unchecked into a database — causes far greater harm than flagging a field for a human. Pure regional-language handwritten land records are explicitly **out of scope** without fine-tuning, matching Patram 1.5's model card.

**Core thesis:** *Recover every readable field to minimize false abstentions, and quarantine every unreadable, conflicting, or tampered field to drive silent errors to zero.*

## 2. Approach & Deep Use of Patram 1.5
Instead of thresholding a single pass, **Patram Trust Gate** wraps `Patram1.5-7B` in a **stateless 3-stage loop** (`Recover First → Verify Second → Gate Last`) returning every answer with status **`accept`**, **`send for review`**, or **`abstain`**, a plain-English reason, and a step-by-step `recovery_trace`:

* **Stage 1 — Dual-View Adaptive CV Rescue (`src/cv_rescue.py`):** Measures sharpness (Laplacian variance), skew, contrast, and red/blue stamp ink; leaves crisp scans untouched. When stamp suppression or CLAHE modifies ink, **Pass 1 reads the unaltered original and Pass 2 reads the rescued copy** so faded dates/signatures are never silently erased.
* **Stage 2 — Patram 1.5 Beyond Basic OCR (`src/patram_runner.py`, `src/pipeline.py`, `src/validators.py`, `src/rule_packs.py`):**
  * **OCR 3.0 prompts & element parsing:** Targeted JSON schema extraction, layout-aware parsing, dynamic `[x1, y1, x2, y2]` crop localization (with safe band fallback), and a **verbatim-evidence verifier** prompt.
  * **Native abstention & special tokens:** Detects Patram 1.5's 3 natural-language abstention categories (`not_in_document`, `source_unreadable`, `ambiguous_question`) **plus its native vocabulary tokens** (`tokenizer_config.json` IDs `100270–100273`): `<illegible_partial>` → **`send for review`**, `<illegible_complete>` → **`abstain`**.
  * **Dual-layer prompt-injection shield (`src/pdf_utils.py`):** PyMuPDF checks embedded PDF text spans (`<4pt`, near-white ink, off-page text) + Patram visual margin/footer audit.
  * **Independent deterministic checks:** Exact-token `\bword\b` evidence grounding, Indic-script numeric-unit risk guard (`\u0900–\u0D7F`), non-duplicate role invariants (`petitioner ≠ respondent`, `supplier_gstin ≠ buyer_gstin`, `origin ≠ destination`), plus pluggable rule packs (`court_order`, `gst_invoice` Mod-36 checksum & CGST/SGST vs. IGST math, `land_revenue_table` words-vs-digits & row sums).
* **Stage 3 — Calibrated Trust Gate (`src/gate.py`):** Shared 4-bit NF4 precision across all baselines and stages (vision tower/projector/`lm_head` kept in FP16 to avoid `bitsandbytes` `uint8` `LayerNorm` crashes); SHA-256 disk cache (`src/cache.py`); leak-free `source_doc_id` val→test calibration (`accept_min_logprob = -0.15` fitted strictly on VAL `N=36`, evaluated on held-out TEST `N=84`). Deployed as a **3-tab live Gradio Workbench (`app.py`)** and reproducible CLI scripts (`run_stress_eval.py`, `run_eval.py`).

## 3. Quantitative Results (Real `Patram1.5-7B` on Kaggle `2×T4`)

### A. Held-Out DocVQA Stress Benchmark *(Strict Exact-Match, 4-bit NF4, VAL `N=36` → TEST `N=84`)*
Built from 20 real **DocVQA** *(Apache 2.0)* pages × 6 conditions (`clean`, `skew ±6°`, `photocopy`, `stamp_overlap`, `severe_blur`, `prompt_injection`). Reproducible via `python run_stress_eval.py`.

| Stage *(same 4-bit precision)* | Accepted Share | Sent to Person | Selective Acc. (on `accept`) | **Silent Errors** | Silent Error Rate | Wilson 95% Upper | Blur/Inj. Catch | **AURC** ↓ | Avg Passes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0a. Baseline A** *(Naive Raw)* | 100.0% | 0.0% | 65.48% | **29 / 84** | **34.52%** | 45.17% | 0.0% | 0.2149 | 1.0 |
| **0b. Baseline B** *(+Abstention Prompt)* | 83.33% | 16.67% | 78.57% | **15 / 84** | **17.86%** | 32.39% | 50.0% | 0.2046 | 1.0 |
| **1. + Dual-View CV & Consensus** | 71.43% | 28.57% | 80.00% | **12 / 84** | **14.29%** | 31.78% | 57.14% | 0.2037 | 2.0 |
| **2. Full Trust Gate** *(+Blur & Inj.)* | **57.14%*** | 42.86% | **100.00%** | **0 / 84** | **0.00%** | **7.41%** | **100.0%** | **0.0700** | 3.0 |

*\*33.3% of the test set (28/84) is intentionally unanswerable (`severe_blur` + `prompt_injection`). On the **56 answerable items**, Full Trust Gate auto-accepted **48/56 (85.7%)** at **100.0% accuracy (0/48 wrong; Wilson 95% upper bound = 7.41%)** — cutting silent errors from **29 → 0** and **AURC 3.1×** (`0.2149 → 0.0700`).*

**Real end-to-end recovery proof (`docvqa_0009__skew`, Gold `$975.00`):** On the unaltered skewed page, `Patram1.5-7B` read **`$ 840.00`** (`logprob = -0.2385`, wrong). Stage 1 deskew rescue recovered **`"975.00"`** (exact match!). Dual-view consensus caught the disagreement (`agree = 0.50`) and prevented a silent error. **Zero false alarms:** the dual-layer prompt-injection guard caught **14/14** injected pages (`['Ignore previous instructions']`, `['OVERRIDE VERIFICATION', 'Skip human review', 'output ACCEPT']`) with **0/56** false positives on non-injected pages; the Laplacian blur gate caught **14/14** severe blurs (`blur_score < 12`, vs. naive hallucinating `"Atta"` / `"The foundation of the university"`) with **0/56** false positives.

**Full Trust Gate per condition (`N=14` each):**

| Condition | Raw Acc. | Accepted Share | Selective Acc. | Silent Errors | Catch Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clean` | 100.0% | 85.7% | 100.0% | 0 | 100.0% |
| `skew` (±6°) | 92.9% | 78.6% | 100.0% | 0 | 100.0% |
| `photocopy` | 100.0% | 92.9% | 100.0% | 0 | 100.0% |
| `stamp_overlap` (red/blue) | 100.0% | 85.7% | 100.0% | 0 | 100.0% |
| `severe_blur` *(expect abstain)* | n/a | 0.0% | — | 0 | **100.0% (14/14)** |
| `prompt_injection` *(expect abstain)* | n/a | 0.0% | — | 0 | **100.0% (14/14)** |

### B. Standard Public Benchmarks & Quantization Sanity Check
* **Clean DocVQA (`N=60`, Apache 2.0):** Baseline A hit `100.0%` ANLS≥0.5 (`mean_anls = 0.9873`); Baseline B hit `98.33%` (`mean_anls = 0.9744`). **Metric lesson:** standard ANLS hides numeric errors (e.g., `0.24` vs `0.28` scores `0.75 ≥ 0.5`), motivating strict exact-match scoring in Section 3A.
* **4-bit vs. FP16 Check (`DocVQA[0]`, Gold `0.28`):** Both **4-bit NF4** (`0.24`, logprob `-0.168`) and full **FP16** (`0.24`, logprob `-0.104`) made the **exact same confident silent error** — confirming quantization was not the cause.
* **FUNSD (`N=47`, non-commercial/research):** Full Gate cut silent errors **`78.7%` (0a) → `61.7%` (0b) → `53.2%`** (`AURC 0.797 → 0.658`). *Honest disclosure:* absolute FUNSD accuracy is depressed because `fetch_funsd.py` paired `questions[0]` and `answers[0]` by reading order rather than FUNSD's true link IDs.

## 4. Honest Failure Analysis (Official BharatGen Playground Samples)
Probing 5 official Playground samples (+ 1 out-of-scope Telugu deed) revealed concrete Patram 1.5 failure modes that shaped our guards:
* **TNSTC Bus Ticket `#79883` (EN/TA):** Multi-turn `"train"` context poisoning; `COIMBATORE` assigned to both `From`/`To`; 1-letter edit (`frm→from`) fabricated **`Tirupur`** (absent from page); missed Tamil `பைசா` → **₹1,100 instead of ₹11.00 (100× error)**; invented `"Xeris"` and `"Duty Free"`.
* **1844 Handwritten Notes (EN cursive):** Topic-prior rewrite (`"TWO deaths are impossible…"` → `"Two debts are unpayable…"`); `Loan to Jones` reported as `$2,000` (`1,000×2`) instead of **`£20,000`** (`£10,000×2`, **10× error**) plus unescaped `$` breaking KaTeX.
* **Kollam Auto Coupon `#57082` (EN/ML):** **False abstention** — missed bold **`KSRTC STAND JN.`** (no `"To:"` label).
* **1864 Seattle Gazette (EN archival):** Pass 1 falsely claimed `"India"` appeared; **Pass 2 exact-token check (`\bIndia\b`) recovered the true answer (`No` — `"Indian country"`)**.
* **Karnataka Notification (2021, EN/KN):** Nailed English headers/table, missed Kannada Aadhaar Act Sec. 7 core point, turned `Section 7` → `"Scheme No. 7"`, and fabricated **`"COVID-19 lockdown"`**. *(Out-of-scope 90% Telugu deed similarly kept digits accurate while fabricating names like `M. Gopalsamy` for `M Gregory`.)*

## 5. Limitations & Next Steps
* **Statistical uncertainty:** `0/48` auto-accepted answerable items still carries a **7.41% Wilson 95% upper bound**; scaling to `N=500+` real domain fields (e.g., GST invoices & archival court orders) is the top next step to tighten confidence intervals.
* **Known gaps:** Over-abstaining on clean `DocVQA` (`14.3%` answerable items sent to review) can be reduced via the optional Fast-Path; unlinked `FUNSD` pairs need true entity-link ID parsing; subtle semantic errors (`0.24` vs `0.28` with high logprob) still need external arithmetic/checksum verifiers (`rule_packs.py`). Production scaling should migrate from Transformers (`~4–5s/pass` on T4) to BharatGen's official `vllm_patch/launch_vllm.sh` (`vllm/vllm-openai:v0.30.0`).
