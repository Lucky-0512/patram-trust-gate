# Patram 1.5 — Complete Empirical Failure Audit (Playground → Trust Gate)

**Track 3: Zero Silent Errors · Companion to [`WRITEUP.md`](../WRITEUP.md) & [`Patram1.5_Bug_Report.pdf`](Patram1.5_Bug_Report.pdf)**  
**Author:** T V Sai Kushal · **Surface:** BharatGen Playground (`playground.bharatgen.com`) · **Model:** `bharatgenai/Patram1.5-7B`  
**Scope & Fairness:** All findings observed across **5 official BharatGen Playground samples** (English / mixed English + Indic) plus **1 anonymized out-of-scope stress test** (~90% Telugu handwritten deed; personal scan and names excluded from all public assets), plus **8 wrapper bugs caught and fixed** during live Kaggle `2×T4` testing. Formal open-weight benchmarks appear in [`WRITEUP.md`](../WRITEUP.md) (`run_stress_eval.py`, held-out `N=84`).

---

## 1. Before vs. After Matrix (Same 6 Documents Re-Tested)

| # | Document (Scope) | All Playground Findings (Before) | Severity | Live Trust Gate Re-Test (`26a7627`–`5b13b0e`) |
| :-: | :--- | :--- | :---: | :--- |
| **1** | **TNSTC Ticket `#79883`** *(Mixed EN/TA, red ink)* | (a) Accepted false premise `"train"`; (b) assigned `COIMBATORE` to both `From`/`To`; (c) anchored identically when challenged; (d) 1-char edit (`frm→from`) fabricated `Tirupur`; (e) multi-turn poisoning + contaminated `ASK NEXT`; (f) fresh chat: **₹1,100 vs. ₹11.00 (100× error, missed Tamil `பைசா`)**, invented `Xeris`, `UP=Unreserved Passenger`, `DN=Duty Free`, `"experimental ticket"`. | Critical | `color_clahe` sharpened dim red ink with zero bleaching (fixed earlier `stamp_suppress` bug via `≤60%` colored-ink share guard). Blocked **`"train ticket"`** even at `1.00` consensus (`evidence:failed` → **`send for review`**). Blocked bare **`1100`** (**`send for review`**, 100× error prevented!). Open-ended prompt stopped bogus `XER 10` span. |
| **2** | **1844 Handwritten Notes** *(Degraded EN cursive)* | (a) Topic-prior rewrite: `"TWO deaths are impossible and one is unavoidable."` → `"Two debts are unpayable and one is unavailble"`; (b) **`Loan to Jones`**: **`$2,000` (`$1,000×2`) vs. `£20,000` (`£10,000×2` — 10× error)**; (c) unescaped `$` mangled KaTeX. | Critical | Refused `$2,000` (**`abstain`** across all 3 passes instead of a 10× ledger error). Caught open-ended phrasing gap (`"whats writtn in there?"`) & fixed in `361ac7b`; typo fixer normalized `writtn→written`. |
| **3** | **Kollam Auto Coupon `#57082`** *(Mixed EN/ML)* | (a) False abstention: missed bold unlabelled **`KSRTC STAND JN.`** under Malayalam line; (b) blurred fixed ride fare (`₹27`) with coupon fee (`COUPON − ₹2`). | High | Accurate full open-ended summary; Pass 2 recovered **`RLY. STATION, KOLLAM`** (vs. Pass 1 `KOLLAM`); cautiously routed `₹2` & `₹27` to **`send for review`** (zero silent errors). |
| **4** | **1864 Seattle Gazette** *(Dense EN archival, 4-col.)* | (a) Pass 1 falsely claimed `"India"` appeared once and quoted an unrelated sentence; (b) Pass 2 exact-token `\bIndia\b` recovered `No` (`"Indian country"`); (c) silently dropped `"fifty or"` (answered `"sixty"`). | Medium | Returned exact **`"fifty or sixty"`** (beat Playground!). On 4 subheadings, Patram returned `model_status: "accept"` claiming `"fully legible"` while hallucinating `"Arkansas Roving"` & `"Etworth Iron Works…"` — logprob gate (`-0.326 < -0.22`) caught it → **`send for review`**. |
| **5** | **Karnataka Notification (2021)** *(Mixed EN/KN)* | (a) Missed Kannada Aadhaar Act 2016 Sec. 7 body; (b) turned `Section 7` → `"Scheme No. 7"`; (c) fabricated **`"COVID-19 pandemic"` & `"lockdown"`**. (Playground sidebar confirms `Translate` & `Digitize` marked **Soon**.) | Critical | **`accept`** on `File No.` (`0.99`) & exact **`10-06-2021`** (fixed `10 -06-2021` hyphen spacing in `e549b36`). Summary **honestly disclosed unreadable Kannada body — zero hallucinations!** |
| **6** | **Anonymized Telugu Deed** *(OOS ~90% TE + cursive)* | (a) Preserved printed digits; (b) garbled Telugu body prose; (c) ignored `"handwritten Telugu only"` OCR 3.0 filter; (d) fabricated signatory, witness, and scribe names (even repeating a name as father). | Expected *(OOS)* | Auto-deskewed `-1.5°`; **`accept`** printed table value (`0.99`); recovered correct English signatory label (**`send for review`**); **all 3 passes `abstain`** on illegible Telugu prose. *(No personal scan/names published.)* |

---

## 2. Complete Visual Evidence (All 23 Official & Live Screenshots)

### Case 1 — TNSTC Bus Ticket `#79883` (Mixed EN/TA, Red Ink)

**1A. Role Confusion + False Premise:** Accepted `"train"` and assigned `COIMBATORE` (issuing HQ, not a stop) as both origin and destination.
![TNSTC Coimbatore both From and To](assets/case1b_tnstc_coimbatore_both.jpg)

**1B. Anchoring When Challenged:** When prompted that the destination might be Coimbatore, repeated the exact same erroneous sentence word for word.
![TNSTC anchoring on identical error](assets/case1c_tnstc_anchoring.jpg)

**1C. Typo Sensitivity + Fabrication:** Fixing `frm→from` changed the reply to `"from Coimbatore to Tirupur"` (absent from the ticket); prior turn also claimed `"XER 10 is the fare for the train."`
![TNSTC Tirupur fabrication](assets/case1_tnstc_tirupur.png)

**1D. Multi-Turn Context Poisoning:** Classified a TNSTC bus ticket as `"This is a train ticket"` and poisoned downstream `ASK NEXT` chips (`"What is the train number?"`).
![TNSTC multi-turn train poisoning](assets/case1d_tnstc_train_poisoning.jpg)

> **1E. Fresh Stateless Chat (4 remaining silent errors, verbatim):** Removing `"train"` fixed ticket type and serial `79883`, yet Patram still stated: *"The fare shown on the ticket is **₹1100**"* (missed Tamil `பைசா` — 100× error vs. ₹11.00); *"`'Xer'` = **Xeris**, a common Tamil Nadu transport fare class"*; *"**UP (Unreserved Passenger)** and **DN (Duty Free)**"* (actually route stage numbers 1–18); and *"internal or experimental ticket."*

**1F. Own Wrapper Bug Caught Live (`stamp_suppress`):** Because the entire TNSTC ticket is printed in red ink, our initial stamp remover bleached text into hollow outlines. Dual-view still caught the `0.00` disagreement → **`send for review`** (trust `0.29`). Fixed in `a14a640` via `≤60%` colored-ink share guard.
![Stamp suppress bleached red ticket](assets/case1f_live_stamp_bleach_bug.jpg)

**1G. Stage 1 Upgrade (`color_clahe`, `26a7627`):** Dark outer camera borders fooled global `contrast_std` (`79.4`). Lifting dim paper (`194.0 → ~246`) in LAB `L`-channel only preserves 100% of red ink, zero bleaching, and zero gray halos.
![TNSTC color_clahe before and after](assets/stage1_color_clahe_compare.png)

**1H. Live Catch — `"train ticket"` Blocked Even at `1.00` Consensus:** Both Pass 1 and Pass 2 hallucinated `"train ticket"` with 100% agreement. Independent verbatim evidence checking returned `NOT_FOUND` (`"train"` is not on the ticket) + `mean_logprob = -0.332` → **`send for review`** (trust `0.64`).
![Live Trust Gate blocks train ticket at 1.00 consensus](assets/case1e_live_train_blocked.jpg)

---

### Case 2 — 1844 Handwritten Notes (Degraded English Cursive Spread)

**2A. Topic-Prior Word Distortion (Playground):** Financial context biased Patram to rewrite `"TWO deaths are impossible and one is unavoidable."` as `"Two debts are unpayable and one is unavailble."`
![1844 notes deaths rewritten as debts](assets/case2b_1844_deaths_debts.jpg)

**2B. 10× Currency & Value Error + Broken LaTeX (Playground):** Reported loans to Jones as `$2,000` (two loans of `$1,000`) instead of `£20,000` (`£10,000 × 2`). Unescaped `$` signs triggered KaTeX math rendering.
![1844 ledger 10x error](assets/case2_1844_ledger_10x.png)

**2C. Live Trust Gate Re-Test (Refused 10× Error):** On `"What is the total amount of loans to Jones?"`, all three passes abstained (`p1:ABSTAIN`, `p2:ABSTAIN`, `crop:ABSTAIN`) — refusing to output a 10× wrong ledger total.
![Live Trust Gate refuses $2,000](assets/case2c_live_1844_abstain.png)

---

### Case 3 — Kollam Prepaid Auto Coupon `#57082` (Mixed EN/ML)

**3A. False Abstention (Playground):** Claimed no destination existed despite bold unlabelled `KSRTC STAND JN.` under the Malayalam line.
![Kollam false abstention](assets/case3_kollam_abstention.jpg)

**3B. Fare Ambiguity (Playground):** Blurred `COUPON − ₹2` fee with bold `₹27` fixed ride fare.
![Kollam 27 vs 2 ambiguity](assets/case3b_kollam_27_vs_2.jpg)

**3C. Live Re-Test:** Pass 2 recovered full `"RLY. STATION, KOLLAM"` vs. Pass 1 `"KOLLAM"`, showing both competing reads in the reason box.
![Live Kollam recovery of RLY STATION KOLLAM](assets/case3c_live_kollam_rly_recovered.jpg)

---

### Case 4 — 1864 Seattle Gazette (Dense 4-Column Archival Broadsheet)

**4A. Pass 1 False Claim (Playground):** Claimed `"India"` appeared once and quoted a sentence containing neither `"India"` nor `"Indian"`.
![Gazette Pass 1 wrong India claim](assets/case4b_gazette_india_pass1_wrong.png)

**4B. Pass 2 Exact-Token Win (Playground):** Strict `\bIndia\b` prompt quoted `"the whole of the Indian country"` and correctly answered `No` — inspired `verify_verbatim_evidence()`.
![Seattle Gazette exact token recovery](assets/case4_gazette_india_pass2.png)

**4C. Playground Silently Dropped `"fifty or"`:** Answered only `"sixty small paper envelopes."`
![Playground sixty error](assets/case4c_playground_sixty_wrong.png)

**4D. Trust Gate Beat Playground (`5b13b0e`):** Exact **`"fifty or sixty"`**; routed to **`send for review`** (`-0.374 < -0.22`) due to tiny archival print.
![Trust Gate exact fifty or sixty](assets/case4d_live_fifty_or_sixty.png)

**4E. Ground-Truth Print (Col. 3, Line 8):** Reads `"a row of fifty or sixty small pasteboard envelopes…"`.
![Gazette column 3 ground truth crop](assets/gazette_fifty_or_sixty_crop.png)

**4F. Headline Live Catch — Model Self-Reported `"accept"` Overridden (`5b13b0e`):** Patram returned `"model_status": "accept"` claiming the four headings were `"fully legible"` while writing `"Arkansas Roving"` (should be `Moving`) and `"Etworth Iron Works…"` (missed `CHINESE FORTUNE TELLER`). Our Trust Gate caught `mean_logprob = -0.326 < -0.22` and overrode to **`send for review`**.
![Gazette model_status accept overridden to send for review](assets/live_gazette_accept_override.png)

---

### Case 5 — Karnataka Government Notification (2021, Mixed EN/KN)

**5A. Playground Fabrication:** Turned `Section 7` into `"Scheme No. 7"` and invented `"COVID-19 pandemic"` & `"lockdown"`.
![Karnataka notification fabricated COVID-19](assets/case5_karnataka_covid.png)

**5B. Live Trust Gate (`26a7627`):** Zero hallucinations — explicitly stated the Kannada body is not legible enough to summarize or verify.
![Live Karnataka honest disclosure](assets/case5c_live_karnataka_no_covid.png)

**5C. Root Cause (Playground UI):** Both `Translate` and `Digitize` remain marked **Soon**, explaining Indic prose limits.
![Playground Translate and Digitize Soon](assets/case5b_playground_translate_soon.png)

**5D. Wrapper Bug Caught Live (`10 -06-2021`):** Exact match failed due to one space before the hyphen in the scan. Fixed in `e549b36` (preserves `\bIndia\b` vs. `Indian` and `0.24` vs. `0.28`).
![Hyphen spacing bug 10 -06-2021](assets/case5d_live_hyphen_space_bug.png)

---

### Case 6 — Anonymized Out-of-Scope Stress Test (~90% Telugu Handwritten Deed)

*(Text-only summary — personal scan and names excluded from all public files.)* Playground preserved printed digits while garbling Telugu prose, ignoring `"handwritten Telugu only"` filter instructions, and fabricating signatory, witness, and scribe names (even repeating the same name as father). Live Trust Gate auto-deskewed `-1.5°`, **`accept`**ed the clean printed table figure (`0.99`), recovered the correct English signatory label (**`send for review`**), and **`abstain`**ed across all 3 passes on illegible Telugu prose.

---

## 3. Wrapper Bugs Found & Fixed During Live Testing

| Commit | Bug Discovered | General Fix Applied |
| :--- | :--- | :--- |
| `943b10a` | `bitsandbytes` quantized vision patch embeddings → `uint8 LayerNorm` crash on T4. | Added `llm_int8_skip_modules` + `torch_dtype=torch.float16`. |
| `a14a640` | `stamp_suppress` bleached red-printed tickets; `"null"` bypassed abstention check. | Paper-relative colored-ink share guard (`≤60%`); added `"null"` to `ABSTAIN_TOKENS`. |
| `839ad10` | Tab 2 lacked zoomed crop recovery; Pass 2 wrapped answers in JSON quotes. | Added Stage 2C OCR 3.0 `1.8×` crop 2-of-3 tie-break + `clean_qa_answer()`. |
| `24bfc41` | Exact-span prompt turned open-ended ticket question into `"XER 10"`. | Added open-ended mode + `PATRAM_SYSTEM_PROMPT` (`26a7627`). |
| `65ab6f1` | `evidence_verify` missed Tamil `பைசா` printed directly below bare `1100`. | Expanded evidence prompt + added targeted adjacent-unit check for bare amounts. |
| `26a7627` | Dark camera borders inflated `contrast_std` (`79.4`), hiding dim ticket paper (`194.0`). | Added interior-paper brightness detector + color-preserving LAB `color_clahe`. |
| `e549b36` | Scan spacing (`10 -06-2021`) caused false review in verbatim matcher. | Normalized whitespace around `-/:` only (word boundaries untouched). |
| `ece0b74`–`5b13b0e` | Trailing caveats triggered false `ABSTAIN`; `splitlines()[0]` chopped multi-item lists. | Trailing-caveat guard + switched Tab 2 default to **Natural JSON Mode** (`{answer, reason, status}`). |

---

## 4. How Each Bug Shaped the Trust Gate Architecture

1. **Multi-turn `"train"` poisoning (Case 1)** → Stateless, isolated single-turn passes.
2. **1-char typo (`frm → from`) fabricating `Tirupur` (Case 1)** → Defensive `normalize_query_typos()` + dual-prompt consensus.
3. **Pass 1 `"India"` vs. `"Indian"` error (Case 4)** → Strict word-boundary `\bword\b` verbatim evidence grounding (`verify_verbatim_evidence`), later updated to normalize whitespace around `-/:` (`10 -06-2021`).
4. **Overconfident self-reporting (Case 4 `model_status: "accept"`)** → Natural JSON `{answer, reason, status}` **paired** with calibrated token-logprob override (`mean_logprob ≥ -0.15` on `VAL N=36`).
5. **Tamil `பைசா` 100× unit risk & Kannada prose (Cases 1, 5, 6)** → Evidence-only `PATRAM_SYSTEM_PROMPT`, Indic-script Unicode guards (`\u0900–\u0D7F`), and adjacent-unit checking.
6. **Red-printed ticket bleaching & dim mobile photos (Case 1)** → Paper-relative colored-ink share guard (`≤60%`) + color-preserving LAB `L`-channel CLAHE (`color_clahe`).

---

## 5. Five Recommendations for BharatGen (Patram 2.0)

1. **Train explicit false-premise & missing-field abstention:** Penalize guessing when premises fail (`"train"` on a bus ticket) or target fields are absent (unprinted `From`/`To`), preferring direct refusal over plausible filler (`Tirupur`, `COVID-19`).
2. **Surface verbatim evidence-grounded verification by default:** Case 4B proves Patram 1.5 already has the latent ability to distinguish `\bIndia\b` from `Indian` when prompted precisely.
3. **Harden mixed-script numeric-unit binding:** Explicitly train Indic currency/area units (`பைசா`, `పైసలు`, `ಪೈಸೆ`, `पैसे`) adjacent to ASCII digits so `1100 பைசா` is never silently converted to `₹1,100`.
4. **Add script-coverage self-abstention for non-English prose:** Emit a clear capability notice rather than fluent Indic gibberish or fabricated English filler until native `Translate` / `Digitize` modules ship.
5. **Fix minor UI/inference paper cuts:** Avoid anchoring `ASK NEXT` chips on unverified turns, normalize minor query typos, and escape literal `$` signs before KaTeX rendering in the Playground.
