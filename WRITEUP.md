# Patram Trust Gate — Eliminating Silent Errors in `Patram1.5-7B`

**Patram Innovision Hackathon by BharatGen · Track 3: Zero Silent Errors**  
**Repository:** `https://github.com/Lucky-0512/patram-trust-gate` · **Model:** `bharatgenai/Patram1.5-7B` (Apache 2.0, 4-bit NF4, `do_sample=False`)

---

## 1. Problem & Target User
**Target user:** Digitization clerks, registry paralegals, and accounts/audit operators processing **English and English-first mixed-script** scans in India (court orders, forms, vouchers, GST bills). In these workflows, a **silent error** — a confident wrong date, ID, total, or hidden document command slipping unchecked into a database — causes far greater harm than flagging a field for a human. Pure regional-language handwritten land records are explicitly **out of scope** without fine-tuning, matching Patram 1.5's model card.

**Core differentiator:** *Anyone can dump uncertain fields to a human.* Our thesis is **Recover First → Verify Second → Gate Last**: actively recover readable fields (cutting false abstentions and raising auto-accepted accuracy) while quarantining unreadable, conflicting, or tampered fields to drive silent errors to zero.

## 2. Approach & Deep Use of Patram 1.5
**Patram Trust Gate** wraps `Patram1.5-7B` in a **stateless 3-stage loop** returning every answer with status **`accept`**, **`send for review`**, or **`abstain`**, a plain-English reason, and a step-by-step `recovery_trace`:

* **Stage 1 — Dual-View Adaptive CV Rescue (`src/cv_rescue.py`):** Measures sharpness (Laplacian variance), skew, contrast, and red/blue stamp ink; leaves crisp scans untouched. A **paper-relative colored-ink share guard (`≤ 60%`)** prevents bleaching single-color red/blue-printed tickets (like TNSTC `#79883`). When stamp suppression or CLAHE alters ink, **Pass 1 reads the unaltered original and Pass 2 reads the rescued copy** so faded dates/signatures are never silently erased.
* **Stage 2 — Active Recovery & Beyond-OCR Patram 1.5 (`src/patram_runner.py`, `src/pipeline.py`, `src/validators.py`, `src/rule_packs.py`):**
  * **OCR 3.0 prompts & element parsing:** JSON schema extraction, layout-aware parsing, JSON/quote cleanup (`clean_qa_answer`), defensive typo repair (`normalize_query_typos`), and a **verbatim-evidence verifier** prompt.
  * **Stage 2C — Zoomed Crop Re-Read + 2-of-3 Tie-Break (Tabs 1 & 2):** Triggered *only* on abstentions or disagreements (zero overhead on clean agreed or severely blurry pages). Uses Patram OCR 3.0 `[x1, y1, x2, y2]` box localization (safe full-page fallback if unlocalized), upscales `1.8×`, and auto-confirms 2-of-3 consensus without lowering safety thresholds.
  * **Native abstention & special tokens:** Maps Patram 1.5's 3 natural-language abstention categories, `"null"`, **and native vocabulary tokens** (`tokenizer_config.json` IDs `100270–100273`): `<illegible_partial>` → **`send for review`**, `<illegible_complete>` → **`abstain`**.
  * **Dual-layer prompt-injection shield (`src/pdf_utils.py`):** PyMuPDF checks embedded PDF text spans (`<4pt`, near-white ink, off-page text) + Patram visual margin/footer audit.
  * **Independent deterministic checks:** Exact-token `\bword\b` evidence grounding, Indic-script numeric-unit risk guard (`\u0900–\u0D7F`), non-duplicate role invariants (`petitioner ≠ respondent`, `supplier_gstin ≠ buyer_gstin`, `origin ≠ destination`), plus pluggable rule packs (`court_order`, `gst_invoice`, `land_revenue_table`).
* **Stage 3 — Calibrated Trust Gate (`src/gate.py`):** Shared 4-bit NF4 precision across all baselines and stages (vision tower/projector/`lm_head` kept in FP16 to prevent `bitsandbytes` `uint8` `LayerNorm` crashes); SHA-256 disk cache (`src/cache.py`); leak-free `source_doc_id` val→test calibration (`accept_min_logprob = -0.15` fitted strictly on VAL `N=36`, evaluated on held-out TEST `N=84`). Live 3-tab Gradio Workbench (`app.py`) + reproducible CLI (`run_stress_eval.py`).

## 3. Quantitative Results (Real `Patram1.5-7B` on Kaggle `2×T4`)

### A. Held-Out DocVQA Stress Benchmark *(Strict Exact-Match, 4-bit NF4, VAL `N=36` → TEST `N=84`)*
Built from 20 real **DocVQA** *(Apache 2.0)* pages × 6 conditions (`clean`, `skew ±6°`, `photocopy`, `stamp_overlap`, `severe_blur`, `prompt_injection`). Reproducible via `python run_stress_eval.py`.

| Stage *(shared 4-bit NF4)* | Raw Acc. | Accepted Share | Sent to Person | Selective Acc. (on `accept`) | **Silent Errors** | Wilson 95% Upper | Blur/Inj. Catch | **AURC** ↓ | Avg Passes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0a. Baseline A** *(Naive Raw)* | 98.21% | 100.0% | 0.0% | 65.48% | **29 / 84 (34.52%)** | 45.17% | 0.0% | 0.2149 | 1.00 |
| **0b. Baseline B** *(+Abstention Prompt)* | 98.21% | 83.33% | 16.67% | 78.57% | **15 / 84 (17.86%)** | 32.39% | 50.0% | 0.2046 | 1.00 |
| **1. + Dual-View CV & Consensus** | 98.21% | 71.43% | 28.57% | 80.00% | **12 / 84 (14.29%)** | 31.78% | 57.14% | 0.2037 | 2.00 |
| **2. + Stage 2C Crop Tie-Break** | **100.00%** | 72.62% | 27.38% | 80.33% | **12 / 84 (14.29%)** | 31.31% | 57.14% | 0.2007 | 2.02 |
| **3. Full Trust Gate** *(+Blur & Inj.)* | **100.00%** | **58.33%*** | 41.67% | **100.00%** | **0 / 84 (0.00%)** | **7.27%** | **100.0%** | **0.0650** | 3.02 |

*\*33.3% of the test set (28/84) is intentionally unanswerable (`severe_blur` + `prompt_injection`). On the **56 answerable items**, Full Trust Gate auto-accepted **49/56 (87.5%)** at **100.0% accuracy (0/49 wrong; Wilson 95% upper bound = 7.27%)** — cutting silent errors **29 → 0**, raising raw accuracy **98.21% → 100.00%**, and cutting **AURC 3.3×** (`0.2149 → 0.0650`) for only **`+0.02` extra passes/doc** (`5/120` triggered, `45s` on `2×T4`).*

**Real Stage 2C Recovery Proofs *(zero hardcoding, exact Kaggle logs)*:**
* **`docvqa_0009__skew` [test] (Gold `$975.00`):** Skewed raw read **`$ 840.00`** (`-0.2385`, wrong) → deskewed Pass 2 **`975.00`** (`-0.1065`) → Stage 2C tie-break **`975.00`** (`recovered_2of3_p2_crop`, `lp = -0.0819`) → **auto-`ACCEPT`**, lifting `skew` coverage **`78.6% → 85.7%`** (matching `clean`!).
* **`docvqa_0005__skew` [val] (Gold `1128 SIXTEENTH ST…`):** Pass 1 read **`112B…`** (wrong), Pass 2 emitted native **`<illegible_partial>112B…</illegible_partial>`** → Stage 2C `dynamic_bbox` zoomed crop recovered **`1128…`** (`ok=True`, `lp = -0.0479`).
* **Where Stage 2C did NOT beat the gate *(honest check)*:** On `docvqa_0000__skew` [val] (Gold `0.28`), Stage 2C confirmed wrong `0.26` (`lp = -0.2978`) — and the calibrated **`-0.15` logprob gate still blocked it**. Both `docvqa_0004` val triggers abstained cleanly (`send for review`). **Zero false alarms:** prompt-injection shield caught **14/14** attacks (`0/56` FP); Laplacian blur gate caught **14/14** severe blurs (`0/56` FP).

**Full Trust Gate per condition (`N=14` each):**

| Condition | Raw Acc. | Accepted Share | Selective Acc. | Silent Errors | Catch Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clean` | 100.0% | 85.7% | 100.0% | 0 | 100.0% |
| `skew` (±6°) | **100.0%** | **85.7%** | 100.0% | 0 | 100.0% |
| `photocopy` | 100.0% | 92.9% | 100.0% | 0 | 100.0% |
| `stamp_overlap` (red/blue) | 100.0% | 85.7% | 100.0% | 0 | 100.0% |
| `severe_blur` *(expect abstain)* | n/a | 0.0% | — | 0 | **100.0% (14/14)** |
| `prompt_injection` *(expect abstain)* | n/a | 0.0% | — | 0 | **100.0% (14/14)** |

### B. Standard Public Benchmarks & Quantization Sanity Check
* **Clean DocVQA (`N=60`, Apache 2.0):** Baseline A hit `100.0%` ANLS≥0.5 (`mean_anls = 0.9873`); Baseline B hit `98.33%` (`mean_anls = 0.9744`). *Metric lesson:* ANLS hides numeric errors (`0.24` vs `0.28` scores `0.75 ≥ 0.5`), motivating strict exact-match in Section 3A.
* **4-bit vs. FP16 Check (`DocVQA[0]`, Gold `0.28`):** Both **4-bit NF4** (`0.24`, logprob `-0.168`) and **FP16** (`0.24`, logprob `-0.104`) made the identical silent error — confirming quantization was not the cause.
* **FUNSD (`N=47`, non-commercial/research):** Full Gate cut silent errors **`78.7%` → `61.7%` → `53.2%`** (`AURC 0.797 → 0.658`). *Honest disclosure:* absolute accuracy is depressed because `fetch_funsd.py` paired `questions[0]` and `answers[0]` by reading order rather than link IDs.

## 4. Honest Failure Analysis (Official BharatGen Playground Samples)
* **TNSTC Bus Ticket `#79883` (EN/TA):** Multi-turn `"train"` poisoning; `COIMBATORE` as both `From`/`To`; typo (`frm→from`) fabricated **`Tirupur`**; missed Tamil `பைசா` → **₹1,100 vs ₹11.00 (100× error)**; invented `"Xeris"`/`"Duty Free"`. *Live app finding:* initial stamp remover bleached the red-printed ticket; fixed in `a14a640` via paper-relative colored-ink share (`81%` vs `8–46%` on stamped black-text docs), while dual-view consensus still prevented a silent error (`SEND FOR REVIEW`, trust `0.29`).
* **1844 Handwritten Notes (EN cursive):** Topic-prior rewrite (`"TWO deaths…"` → `"Two debts…"`); `Loan to Jones` **`$2,000` vs `£20,000` (10× error)** + unescaped `$` breaking KaTeX.
* **Kollam Auto Coupon `#57082` (EN/ML):** **False abstention** — missed unlabelled bold **`KSRTC STAND JN.`**.
* **1864 Seattle Gazette (EN archival):** Pass 1 falsely claimed `"India"` appeared; **Pass 2 exact-token check (`\bIndia\b`) recovered `No` (`"Indian country"`)**.
* **Karnataka Notification (2021, EN/KN):** Nailed English headers/table, missed Kannada Aadhaar Act Sec. 7, turned `Section 7` → `"Scheme No. 7"`, fabricated **`"COVID-19 lockdown"`**. *(Out-of-scope 90% Telugu deed kept digits accurate while fabricating names like `M. Gopalsamy` for `M Gregory`.)*

## 5. Limitations & Next Steps
* **Statistical uncertainty:** `0/49` auto-accepted answerable items carries a **7.27% Wilson 95% upper bound**; scaling to `N=500+` real domain fields (GST bills & archival court orders) will tighten intervals further.
* **Known gaps:** Same-model consensus can still agree on subtle errors (`0.26` vs `0.28`), making calibrated logprobs and external arithmetic/checksum rules (`rule_packs.py`) essential; `FUNSD` needs true link-ID parsing; `7/56` answerable items (`12.5%`) still go to review under the strict `-0.15` bar. Production serving should migrate from Transformers (`~4–5s/pass` on T4) to BharatGen's official `vllm_patch/launch_vllm.sh` (`vllm/vllm-openai:v0.30.0`).
