# Patram 1.5 — Empirical Failure Audit (Playground → Trust Gate)

**Track 3: Zero Silent Errors · Companion to `WRITEUP.md` & [`Patram1.5_Bug_Report.pdf`](Patram1.5_Bug_Report.pdf)**  
**Surface:** BharatGen Playground (`playground.bharatgen.com`) · **Model:** `bharatgenai/Patram1.5-7B`  
**Scope & Fairness:** 5 official BharatGen Playground samples (English / mixed English + Indic) + 1 anonymized out-of-scope stress test (~90% Telugu handwritten deed; personal scan and names excluded). Formal open-weight benchmarks appear in [`WRITEUP.md`](../WRITEUP.md) (`run_stress_eval.py`, held-out `N=84`).

---

## 1. Before vs. After Matrix (Same Documents Re-Tested)

| # | Document (Scope) | Official Playground (Before) | Severity | Patram Trust Gate Live (`26a7627`–`5b13b0e`) |
| :-: | :--- | :--- | :---: | :--- |
| **1** | **TNSTC Ticket `#79883`** *(Mixed EN/TA, red ink)* | Multi-turn `"train"` poisoning; `COIMBATORE` as both `From`/`To`; typo (`frm→from`) fabricated `Tirupur`; missed Tamil `பைசா` (**₹1,100 vs ₹11.00 — 100× error**); invented `Xeris` / `Duty Free`. | Critical | `color_clahe` sharpened dim red ink with zero bleaching (fixed via `≤60%` colored-ink share guard). Blocked **`"train ticket"`** even at `1.00` consensus (`evidence:failed` → **`send for review`**). Blocked bare **`1100`** (**`send for review`**, 100× error prevented!). |
| **2** | **1844 Handwritten Notes** *(Degraded EN cursive)* | Topic-prior rewrite (`"TWO deaths…"` → `"Two debts…"`); **`Loan to Jones`**: **`$2,000` (`1,000×2`) vs. `£20,000` (`£10,000×2`, 10× error)** + unescaped `$` breaking LaTeX. | Critical | Refused `$2,000` (**`abstain`** instead of a 10× ledger error). Caught open-ended phrasing gap (`"whats writtn in there?"`) & fixed in `361ac7b`. |
| **3** | **Kollam Auto Coupon `#57082`** *(Mixed EN/ML)* | False abstention: missed unlabelled bold **`KSRTC STAND JN.`**; blurred fixed ride fare (`₹ 27`) with coupon fee (`₹ 2`). | High | Accurate full summary; Pass 2 recovered **`RLY. STATION, KOLLAM`** (vs. Pass 1 `KOLLAM`); cautiously flagged `₹ 2` / `₹ 27` (**`send for review`**, zero silent errors). |
| **4** | **1864 Seattle Gazette** *(EN archival, dense 4-col)* | Dropped `"fifty or"` (answered `"sixty"`); Pass 1 falsely claimed `"India"` appeared (wrong quote; Pass 2 `\bIndia\b` recovered `No`). | Medium | **Exact `"fifty or sixty"`** (beat Playground!). When Patram returned `model_status: "accept"` claiming `"fully legible"` while hallucinating `"Arkansas Roving"` & `"Etworth Iron Works…"`, our logprob gate (`-0.326 < -0.22`) caught it → **`send for review`**. |
| **5** | **Karnataka Notification (2021)** *(Mixed EN/KN)* | Nailed English headers/table, but missed Kannada Aadhaar Act Sec. 7; turned `Section 7` → `"Scheme No. 7"`; fabricated **`"COVID-19 pandemic"` & `"lockdown"`**. | Critical | **`accept`** `File No.` (`0.99`) & exact **`10-06-2021`** (fixed `10 -06-2021` hyphen spacing in `e549b36`). Summary **honestly disclosed unreadable Kannada body — zero hallucinations!** |
| **6** | **Anonymized Telugu Deed** *(Out-of-scope ~90% TE + cursive)* | Preserved printed numbers, garbled Telugu body, ignored `"handwritten Telugu only"` filter, fabricated signatory, witness, and scribe names. | Expected *(OOS)* | Auto-deskewed `-1.5°`; **`accept`** clean printed table value (`0.99`); recovered correct English signatory label (**`send for review`**); **all 3 passes `abstain`** on illegible Telugu prose. |

---

## 2. Visual Evidence (Official BharatGen Samples & Live Re-Tests)

### Case 1 — TNSTC Ticket `#79883`: 1-letter edit fabricates `Tirupur`
![TNSTC Tirupur fabrication](assets/case1_tnstc_tirupur.png)

### Case 2 — 1844 Handwritten Notes: 10× error (`$2,000` vs. `£20,000`) & broken LaTeX
![1844 ledger 10x error](assets/case2_1844_ledger_10x.png)

### Case 3 — Kollam Auto Coupon `#57082`: False abstention on `KSRTC STAND JN.`
![Kollam false abstention](assets/case3_kollam_abstention.jpg)

### Case 4 — 1864 Seattle Gazette: Exact-token `\bIndia\b` prompt fixes Pass 1
![Seattle Gazette exact token recovery](assets/case4_gazette_india_pass2.png)

### Case 5 — Karnataka Notification (2021): Fabricated `"COVID-19 pandemic"` & `"lockdown"`
![Karnataka notification fabricated COVID-19](assets/case5_karnataka_covid.png)

### Stage 1 Fix — Color-preserving LAB CLAHE (`color_clahe`) on TNSTC `#79883`
![TNSTC color_clahe before and after](assets/stage1_color_clahe_compare.png)

### Live Trust Gate Catch — Self-reported `model_status: "accept"` overridden to `send for review` (`5b13b0e`)
![Gazette model_status accept overridden to send for review](assets/live_gazette_accept_override.png)

### Ground-Truth Verification — Exact 1864 Print (`"fifty or sixty"`, Col. 3)
![Gazette column 3 ground truth crop](assets/gazette_fifty_or_sixty_crop.png)

---

## 3. How Each Bug Shaped the Trust Gate Architecture

1. **Multi-turn `"train"` poisoning (Case 1)** → Stateless, isolated single-turn passes.
2. **1-char typo (`frm → from`) fabricating `Tirupur` (Case 1)** → Defensive `normalize_query_typos()` + dual-prompt consensus.
3. **Pass 1 `"India"` vs. `"Indian"` error (Case 4)** → Strict word-boundary `\bword\b` verbatim evidence grounding (`verify_verbatim_evidence`), later updated to normalize whitespace around `-/:` (`10 -06-2021`).
4. **Overconfident self-reporting (Case 4 `model_status: "accept"`)** → Natural JSON `{answer, reason, status}` **paired** with calibrated token-logprob override (`mean_logprob ≥ -0.15` on `VAL N=36`).
5. **Tamil `பைசா` 100× unit risk & Kannada prose (Cases 1, 5, 6)** → Evidence-only `PATRAM_SYSTEM_PROMPT`, Indic-script Unicode guards (`\u0900–\u0D7F`), and adjacent-unit checking.
6. **Red-printed ticket bleaching & dim mobile photos (Case 1)** → Paper-relative colored-ink share guard (`≤60%`) + color-preserving LAB `L`-channel CLAHE (`color_clahe`).

---

## 4. Five Recommendations for BharatGen (Patram 2.0)

1. **Train explicit false-premise & missing-field abstention:** Prefer direct refusal over plausible guesses (`Tirupur`, `COVID-19`) when target fields or premises fail.
2. **Surface verbatim evidence-grounded verification by default:** Case 4 proves Patram 1.5 already has the latent ability to distinguish `\bIndia\b` from `Indian` when prompted tightly.
3. **Harden mixed-script numeric-unit binding:** Explicitly train Indic currency/area units (`பைசா`, `పైసలు`, `ಪೈಸೆ`, `पैसे`) adjacent to ASCII digits so `1100 பைசா` is never read as `₹1,100`.
4. **Add script-coverage self-abstention for non-English prose:** Emit a clear capability notice until native Indic digitization/translation ships.
5. **Fix minor UX paper cuts:** Do not anchor follow-up chips on unverified turns, normalize minor prompt typos, and escape literal `$` signs before KaTeX rendering.
