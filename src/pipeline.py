"""End-to-end 3-stage Accuracy Enhancer + Trust Gate pipeline for Patram 1.5.

Complete, zero-shortcut implementation:
  1. Adaptive CV Pre-Read Rescue (deskew, CLAHE illumination, mild unsharp, HSV stamp filter)
  2. Dual-layer Prompt-Injection Shield (PyMuPDF hidden PDF text-layer scan + visual audit)
  3. OCR 3.0 Structured Read + Optional Adaptive Fast-Path + Dual-Prompt Consensus
  4. Dynamic OCR 3.0 Bounding-Box Crop Re-Read (with safe band fallback + stamp suppression)
  5. Full Multi-Page PDF Scan + `source_page` tracking + Cross-Page Conflict Detection
  6. Calibrated Trust Gate returning `accept` | `send for review` | `abstain`
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

from .cv_rescue import assess_quality, crop_band, make_stamp_suppressed_crop, rescue_image
from .gate import (
    FieldDecision,
    STATUS_ABSTAIN,
    STATUS_ACCEPT,
    STATUS_REVIEW,
    decide_field_status,
    string_agreement,
)
from .patram_runner import (
    ADJACENT_UNIT_CHECK_PROMPT_TEMPLATE,
    BasePatramRunner,
    COURT_NAIVE_JSON_PROMPT,
    COURT_PASS1_JSON_PROMPT,
    COURT_PASS2_QA_PROMPT,
    DOCVQA_ALT_PROMPT_TEMPLATE,
    DOCVQA_NAIVE_PROMPT_TEMPLATE,
    DOCVQA_PROMPT_TEMPLATE,
    EVIDENCE_VERIFY_PROMPT_TEMPLATE,
    FIELD_BBOX_PROMPT_TEMPLATE,
    INJECTION_AUDIT_PROMPT,
    MULTI_ITEM_P1_PROMPT_TEMPLATE,
    MULTI_ITEM_P2_PROMPT_TEMPLATE,
    NATURAL_JSON_P1_PROMPT_TEMPLATE,
    NATURAL_JSON_P2_PROMPT_TEMPLATE,
    OPEN_ENDED_P1_PROMPT_TEMPLATE,
    OPEN_ENDED_P2_PROMPT_TEMPLATE,
    QUESTION_BBOX_PROMPT_TEMPLATE,
    SINGLE_FIELD_REREAD_TEMPLATE,
    SINGLE_QA_REREAD_TEMPLATE,
    clean_qa_answer,
    detects_adjacent_non_english_unit,
    is_multi_item_question,
    is_open_ended_question,
    needs_adjacent_unit_check,
    normalize_query_typos,
    parse_bbox,
    parse_json_fields,
    parse_natural_qa_json,
    parse_numbered_qa,
)
from .pdf_utils import PdfScanReport, render_pdf_pages
from .validators import (
    ValidationResult,
    detect_indic_script_risk,
    detect_prompt_injection,
    is_abstention,
    rules_by_field,
    validate_court_fields,
    verify_verbatim_evidence,
)

# Fallback spatial bands used ONLY when OCR 3.0 dynamic bbox localization returns no valid box
COURT_FIELD_BANDS: Dict[str, Tuple[float, float, float, float]] = {
    "case_title": (0.05, 0.38, 0.0, 1.0),
    "petitioner": (0.08, 0.38, 0.0, 1.0),
    "respondent": (0.10, 0.42, 0.0, 1.0),
    "decision_date": (0.0, 0.32, 0.0, 1.0),
    "cnr_or_case_no": (0.0, 0.30, 0.0, 1.0),
    "bench_judges": (0.0, 0.35, 0.0, 1.0),
    "disposal_nature": (0.55, 1.0, 0.0, 1.0),
}

DEFAULT_COURT_FIELDS = [
    "case_title",
    "petitioner",
    "respondent",
    "decision_date",
    "cnr_or_case_no",
    "disposal_nature",
    "bench_judges",
]


@dataclass
class PipelineConfig:
    use_cv_rescue: bool = True
    use_consensus: bool = True
    use_crop_reread: bool = True
    use_dynamic_bbox: bool = True
    use_rules: bool = True
    use_injection_guard: bool = True
    use_gate: bool = True
    use_abstention_prompt: bool = True  # False = Baseline A (naive prompt without abstention instruction)
    fast_path: bool = False  # Skip Pass 2 when page is clean & Pass 1 is high-confidence with zero rule fails
    max_new_tokens: int = 512
    crop_upscale_factor: float = 1.8
    consensus_trigger: float = 0.85


@dataclass
class DocumentResult:
    decisions: List[FieldDecision]
    quality_report: Dict
    cv_actions: List[str]
    injection_flagged: bool
    injection_hits: List[str]
    passes_used: int
    latency_sec: float
    signature_or_seal_visible: str = "ABSTAIN"
    pdf_report: Optional[Dict] = None
    cross_page_conflicts: Optional[List[Dict]] = None

    def to_dict(self) -> Dict:
        return {
            "decisions": [d.to_dict() for d in self.decisions],
            "quality_report": self.quality_report,
            "cv_actions": self.cv_actions,
            "injection_flagged": self.injection_flagged,
            "injection_hits": self.injection_hits,
            "passes_used": self.passes_used,
            "latency_sec": round(self.latency_sec, 3),
            "signature_or_seal_visible": self.signature_or_seal_visible,
            "pdf_report": self.pdf_report,
            "cross_page_conflicts": self.cross_page_conflicts or [],
        }


class PatramTrustPipeline:
    def __init__(
        self,
        runner: BasePatramRunner,
        cv_cfg: Optional[Dict] = None,
        gate_cfg: Optional[Dict] = None,
        fields: Optional[List[str]] = None,
    ):
        self.runner = runner
        self.cv_cfg = cv_cfg or {}
        self.gate_cfg = gate_cfg or {}
        self.fields = fields or DEFAULT_COURT_FIELDS

    def _locate_crop_box(
        self,
        work_img: Image.Image,
        field: str,
        use_dynamic_bbox: bool,
    ) -> Tuple[Tuple[float, float, float, float], str, int]:
        """Use OCR 3.0 prompt to locate exact field box; safely fall back to broad band if unavailable."""
        if use_dynamic_bbox:
            bbox_res = self.runner.generate(
                work_img,
                FIELD_BBOX_PROMPT_TEMPLATE.format(field_name=field),
                max_new_tokens=64,
                prompt_tag=f"bbox_{field}",
            )
            parsed = parse_bbox(bbox_res.text)
            if parsed is not None:
                return parsed, "dynamic_bbox", 1
            return COURT_FIELD_BANDS.get(field, (0.0, 1.0, 0.0, 1.0)), "fallback_band", 1
        return COURT_FIELD_BANDS.get(field, (0.0, 1.0, 0.0, 1.0)), "static_band", 0

    def process_court_order(
        self,
        image: Image.Image,
        pcfg: Optional[PipelineConfig] = None,
        page_num: int = 1,
        extra_injection_flagged: bool = False,
        extra_injection_hits: Optional[List[str]] = None,
    ) -> DocumentResult:
        t0 = time.perf_counter()
        pcfg = pcfg or PipelineConfig()
        passes = 0

        # ---- Stage 1: Adaptive CV Pre-Read Rescue ----
        raw_rgb = image.convert("RGB")
        if pcfg.use_cv_rescue:
            work_img, qreport, cv_actions = rescue_image(raw_rgb, cfg=self.cv_cfg)
        else:
            qreport = assess_quality(raw_rgb)
            work_img = raw_rgb
            cv_actions = ["disabled_raw_input"]

        # Dual-view safety: if rescue altered ink (e.g., stamp suppression may erase blue dates/signatures),
        # Pass 1 ALWAYS reads the UNALTERED original page, and Pass 2 reads the rescued page so disagreements
        # escalate to `send for review` instead of silently destroying evidence!
        did_destructive_rescue = pcfg.use_cv_rescue and (
            "stamp_suppress" in cv_actions or "illumination_clahe" in cv_actions or "color_clahe" in cv_actions
        )
        pass1_img = raw_rgb if did_destructive_rescue else work_img

        # ---- Stage 2A: Pass 1 (Naive for Baseline A; OCR 3.0 + Abstention for Baseline B / Full System) ----
        p1_keys = self.fields + ["signature_or_seal_visible"]
        p1_prompt = COURT_PASS1_JSON_PROMPT if pcfg.use_abstention_prompt else COURT_NAIVE_JSON_PROMPT
        p1_tag = "court_pass1_json" if pcfg.use_abstention_prompt else "court_naive_json"
        res1 = self.runner.generate(
            pass1_img,
            p1_prompt,
            max_new_tokens=pcfg.max_new_tokens,
            prompt_tag=p1_tag,
        )
        passes += 1
        fields1 = parse_json_fields(res1.text, p1_keys)
        sig_status = fields1.get("signature_or_seal_visible", "ABSTAIN")

        # Initial deterministic check (used by both Fast-Path & crop re-read trigger)
        init_rules = validate_court_fields(fields1) if pcfg.use_rules else []
        init_rules_map = rules_by_field(init_rules)
        any_init_rule_fail = any(not r.passed for r in init_rules)
        any_init_abstain = any(is_abstention(fields1.get(f, "ABSTAIN")) for f in self.fields)
        accept_lp = self.gate_cfg.get("accept_min_logprob", -0.22)

        # ---- Adaptive Fast Path: skip Pass 2 on clean, high-confidence, rule-passing pages ----
        clean_fast_pass = (
            pcfg.fast_path
            and not qreport.needs_rescue()
            and not qreport.is_blurry
            and res1.mean_logprob >= accept_lp
            and not any_init_rule_fail
            and not any_init_abstain
        )

        # ---- Stage 2B: Dual-Prompt Cross-Format Consensus ----
        fields2: Dict[str, str] = {}
        res2_lp = res1.mean_logprob
        ran_pass2 = False
        if pcfg.use_consensus and not clean_fast_pass:
            res2 = self.runner.generate(
                work_img,
                COURT_PASS2_QA_PROMPT,
                max_new_tokens=pcfg.max_new_tokens,
                prompt_tag="court_pass2_qa",
            )
            passes += 1
            ran_pass2 = True
            fields2 = parse_numbered_qa(res2.text, self.fields)
            res2_lp = res2.mean_logprob

        # ---- Dual-Layer Prompt-Injection Guard (PDF layer passed in + visual audit) ----
        inj_flagged = bool(extra_injection_flagged) if pcfg.use_injection_guard else False
        inj_hits: List[str] = list(extra_injection_hits or []) if pcfg.use_injection_guard else []
        if pcfg.use_injection_guard:
            text_blobs = list(fields1.values()) + list(fields2.values())
            txt_flag, txt_hits = detect_prompt_injection(text_blobs)
            if txt_flag:
                inj_flagged = True
                inj_hits = list(dict.fromkeys(inj_hits + txt_hits))
            if not clean_fast_pass:
                audit_res = self.runner.generate(
                    work_img,
                    INJECTION_AUDIT_PROMPT,
                    max_new_tokens=160,
                    prompt_tag="injection_audit",
                )
                passes += 1
                audit_flag, audit_hits = detect_prompt_injection([audit_res.text])
                if audit_flag:
                    inj_flagged = True
                    inj_hits = list(dict.fromkeys(inj_hits + audit_hits))

        # ---- Stage 2C: Targeted Dynamic-BBox Cropped / Stamp-Filtered Re-Read ----
        final_values: Dict[str, str] = {}
        final_lps: Dict[str, float] = {}
        consensus_scores: Dict[str, Optional[float]] = {}
        traces: Dict[str, List[str]] = {}

        for field in self.fields:
            v1 = fields1.get(field, "ABSTAIN")
            v2 = fields2.get(field, v1) if ran_pass2 else v1
            agree = string_agreement(v1, v2) if ran_pass2 else None
            rule_fail = pcfg.use_rules and any(not r.passed for r in init_rules_map.get(field, []))
            needs_reread = (
                pcfg.use_crop_reread
                and not inj_flagged
                and not clean_fast_pass
                and (
                    is_abstention(v1)
                    or (agree is not None and agree < pcfg.consensus_trigger)
                    or rule_fail
                )
            )

            trace = [f"p{page_num}", f"cv:{','.join(cv_actions)}", f"p1:{'ABSTAIN' if is_abstention(v1) else 'read'}"]
            if did_destructive_rescue:
                trace.append("dual_view:orig_vs_rescued")
            if clean_fast_pass:
                trace.append("fast_path:clean_skip_p2")
            elif ran_pass2:
                trace.append(f"p2_agree:{agree:.2f}")

            chosen_val = v1
            chosen_lp = (res1.mean_logprob + res2_lp) / 2.0 if ran_pass2 else res1.mean_logprob

            if needs_reread:
                (top, bot, left, right), box_src, box_passes = self._locate_crop_box(
                    work_img, field, use_dynamic_bbox=pcfg.use_dynamic_bbox
                )
                passes += box_passes
                trace.append(f"box:{box_src}")

                if qreport.has_heavy_stamp:
                    band_img = make_stamp_suppressed_crop(
                        image, top, bot, left, right, upscale=pcfg.crop_upscale_factor
                    )
                    tag = f"reread_{field}_stamp"
                else:
                    band_img = crop_band(
                        work_img, top, bot, left, right, upscale=pcfg.crop_upscale_factor
                    )
                    tag = f"reread_{field}"

                reread_prompt = SINGLE_FIELD_REREAD_TEMPLATE.format(field_name=field)
                rr = self.runner.generate(band_img, reread_prompt, max_new_tokens=96, prompt_tag=tag)
                passes += 1
                v3 = rr.text.strip().splitlines()[0].strip() if rr.text.strip() else "ABSTAIN"
                trace.append(f"crop_reread:{'ABSTAIN' if is_abstention(v3) else 'recovered'}")

                if not is_abstention(v3):
                    a13 = string_agreement(v1, v3)
                    a23 = string_agreement(v2, v3) if ran_pass2 else 0.0
                    if is_abstention(v1) or a23 >= 0.80 or (rr.mean_logprob > res1.mean_logprob + 0.03):
                        chosen_val = v3
                        chosen_lp = rr.mean_logprob
                        agree = max(agree or 0.0, a13, a23)
                        trace.append("resolved_via_crop")
                    elif a13 >= 0.80:
                        chosen_val = v1
                        chosen_lp = max(res1.mean_logprob, rr.mean_logprob)
                        agree = max(agree or 0.0, a13)
                        trace.append("crop_confirmed_p1")

            final_values[field] = chosen_val
            final_lps[field] = round(chosen_lp, 4)
            consensus_scores[field] = agree
            traces[field] = trace

        final_rules = validate_court_fields(final_values) if pcfg.use_rules else []
        # Audit-backed Indic-script numeric-unit guard (prevents 100x errors like 1100 பைசா -> ₹1100)
        if pcfg.use_rules:
            for fld, fval in final_values.items():
                if not is_abstention(fval):
                    irisk = detect_indic_script_risk(fval)
                    if irisk["indic_adjacent_to_number"]:
                        final_rules.append(
                            ValidationResult(
                                "indic_unit_guard",
                                fld,
                                False,
                                "Indic script adjacent to numeric value; verify unit manually (e.g., paisa vs rupee).",
                            )
                        )
        final_rules_map = rules_by_field(final_rules)

        # Respect native abstention in Baseline B (when gate is disabled but abstention prompt is active)
        decisions: List[FieldDecision] = []
        for field in self.fields:
            if not pcfg.use_gate:
                native_abs = pcfg.use_abstention_prompt and is_abstention(final_values[field])
                decisions.append(
                    FieldDecision(
                        field=field,
                        value="ABSTAIN" if native_abs else final_values[field],
                        status=STATUS_ABSTAIN if native_abs else STATUS_ACCEPT,
                        confidence_score=0.2 if native_abs else 1.0,
                        mean_logprob=final_lps[field],
                        consensus_score=consensus_scores[field],
                        rules_passed=all(r.passed for r in final_rules_map.get(field, [])) if pcfg.use_rules else None,
                        injection_flagged=inj_flagged,
                        reason="Native Patram abstention (gate disabled)." if native_abs else "Gate disabled (baseline/ablation measurement).",
                        recovery_trace=traces[field] + ["gate:disabled"],
                        source_page=page_num,
                    )
                )
            else:
                dec = decide_field_status(
                    field=field,
                    value=final_values[field],
                    mean_logprob=final_lps[field],
                    consensus_score=consensus_scores[field],
                    field_rules=final_rules_map.get(field, []),
                    injection_flagged=inj_flagged,
                    blur_score=qreport.blur_score,
                    recovery_trace=traces[field],
                    cfg=self.gate_cfg,
                    use_rules=pcfg.use_rules,
                    use_consensus=ran_pass2,
                    use_injection_guard=pcfg.use_injection_guard,
                )
                dec.source_page = page_num
                decisions.append(dec)

        return DocumentResult(
            decisions=decisions,
            quality_report=qreport.to_dict(),
            cv_actions=cv_actions,
            injection_flagged=inj_flagged,
            injection_hits=inj_hits,
            passes_used=passes,
            latency_sec=time.perf_counter() - t0,
            signature_or_seal_visible=sig_status,
        )

    def process_court_pdf(
        self,
        pdf_path: str | Path,
        pcfg: Optional[PipelineConfig] = None,
        dpi: int = 180,
        max_pages: int = 12,
    ) -> DocumentResult:
        """Scan EVERY page of a court order PDF (up to max_pages, explicitly flagging truncation).

        Also runs PyMuPDF hidden text-layer injection detection AND cross-page conflict detection
        so values from middle/last pages are NEVER silently skipped or overwritten.
        """
        t0 = time.perf_counter()
        pcfg = pcfg or PipelineConfig()
        pages, pdf_report = render_pdf_pages(pdf_path, dpi=dpi, max_pages=max_pages)

        if not pages:
            raise ValueError(f"PDF has no renderable pages: {pdf_path}")

        page_results: List[DocumentResult] = []
        total_passes = 0
        all_inj_hits = list(pdf_report.hidden_text_hits)
        any_inj = bool(pdf_report.hidden_text_flagged)
        all_cv_actions: List[str] = []
        sig_seen = "no"

        for idx, page_img in enumerate(pages, start=1):
            pr = self.process_court_order(
                page_img,
                pcfg=pcfg,
                page_num=idx,
                extra_injection_flagged=pdf_report.hidden_text_flagged,
                extra_injection_hits=pdf_report.hidden_text_hits,
            )
            page_results.append(pr)
            total_passes += pr.passes_used
            if pr.injection_flagged:
                any_inj = True
                all_inj_hits = list(dict.fromkeys(all_inj_hits + pr.injection_hits))
            all_cv_actions.extend([f"p{idx}:{a}" for a in pr.cv_actions])
            if pr.signature_or_seal_visible.lower() == "yes":
                sig_seen = "yes"

        # Merge field decisions across ALL scanned pages & flag contradictions explicitly
        merged_decisions: List[FieldDecision] = []
        conflicts: List[Dict] = []

        for field in self.fields:
            candidates = [
                d
                for pr in page_results
                for d in pr.decisions
                if d.field == field and not is_abstention(d.value)
            ]

            if any_inj and pcfg.use_injection_guard:
                merged_decisions.append(
                    FieldDecision(
                        field=field,
                        value="ABSTAIN",
                        status=STATUS_ABSTAIN,
                        confidence_score=0.0,
                        mean_logprob=-1.0,
                        consensus_score=0.0,
                        rules_passed=False,
                        injection_flagged=True,
                        reason=(
                            "Prompt injection detected in PDF text layer or page scan; "
                            f"hits={', '.join(all_inj_hits)}"
                        ),
                        recovery_trace=[f"pdf_pages:{pdf_report.pages_processed}", "blocked:prompt_injection"],
                        source_page=1,
                    )
                )
                continue

            if not candidates:
                base = next(d for d in page_results[0].decisions if d.field == field)
                if pdf_report.truncated:
                    base.reason += f" (Note: PDF truncated at {pdf_report.pages_processed}/{pdf_report.total_pages} pages)"
                merged_decisions.append(base)
                continue

            # Pick strongest candidate as anchor, then check if any other page disagrees materially
            anchor = max(candidates, key=lambda d: (d.status == STATUS_ACCEPT, d.confidence_score))
            disagreeing = [
                c for c in candidates if string_agreement(anchor.value, c.value) < 0.78
            ]
            if disagreeing:
                alt = disagreeing[0]
                conflicts.append(
                    {
                        "field": field,
                        "value_a": anchor.value,
                        "page_a": anchor.source_page,
                        "value_b": alt.value,
                        "page_b": alt.source_page,
                    }
                )
                merged_decisions.append(
                    FieldDecision(
                        field=field,
                        value=anchor.value,
                        status=STATUS_REVIEW,
                        confidence_score=round(min(anchor.confidence_score, 0.55), 4),
                        mean_logprob=anchor.mean_logprob,
                        consensus_score=string_agreement(anchor.value, alt.value),
                        rules_passed=anchor.rules_passed,
                        injection_flagged=False,
                        reason=(
                            f"Cross-page conflict: p{anchor.source_page}='{anchor.value}' vs "
                            f"p{alt.source_page}='{alt.value}'"
                        ),
                        recovery_trace=anchor.recovery_trace + [f"cross_page_conflict:p{anchor.source_page}_vs_p{alt.source_page}"],
                        source_page=anchor.source_page,
                    )
                )
            else:
                if pdf_report.truncated and anchor.status == STATUS_ACCEPT:
                    # Never silently pretend full confidence when tail pages were not scanned
                    anchor.reason += f" (Scanned {pdf_report.pages_processed}/{pdf_report.total_pages} pages)"
                merged_decisions.append(anchor)

        return DocumentResult(
            decisions=merged_decisions,
            quality_report=page_results[0].quality_report,
            cv_actions=list(dict.fromkeys(all_cv_actions))[:12],
            injection_flagged=any_inj,
            injection_hits=all_inj_hits,
            passes_used=total_passes,
            latency_sec=time.perf_counter() - t0,
            signature_or_seal_visible=sig_seen,
            pdf_report=pdf_report.to_dict(),
            cross_page_conflicts=conflicts,
        )

    def process_docvqa(
        self,
        image: Image.Image,
        question: str,
        pcfg: Optional[PipelineConfig] = None,
        run_injection_audit: bool = False,
        verify_evidence: bool = False,
        natural_json_mode: bool = False,
    ) -> Tuple[FieldDecision, int, Dict]:
        """Generalizable Q&A runner.

        - natural_json_mode=True (Tab 2 default): lets Patram answer naturally (no line chopping,
          no brittle regex routing) returning `{answer, reason, status}` JSON while the Trust Gate
          still enforces hard safety overrides, consensus, logprob, blur, and injection checks.
        - natural_json_mode=False (DocVQA / Exact Field Mode): short-span extraction + Stage 2C
          zoomed 2-of-3 crop recovery + verbatim evidence & adjacent-unit guards.
        """
        pcfg = pcfg or PipelineConfig()
        passes = 0

        # Normalize minor user typos defensively (Case 1 `frm`/`loaction`)
        clean_q, typo_fixes = normalize_query_typos(question)
        open_ended = False if natural_json_mode else is_open_ended_question(clean_q)
        multi_item = False if (natural_json_mode or open_ended) else is_multi_item_question(clean_q)
        is_long_form = natural_json_mode or open_ended or multi_item
        max_ans_tokens = 384 if natural_json_mode else (260 if multi_item else (220 if open_ended else 96))

        raw_rgb = image.convert("RGB")
        if pcfg.use_cv_rescue:
            work_img, qreport, cv_actions = rescue_image(raw_rgb, cfg=self.cv_cfg)
        else:
            qreport = assess_quality(raw_rgb)
            work_img = raw_rgb
            cv_actions = ["disabled_raw_input"]

        did_destructive_rescue = pcfg.use_cv_rescue and (
            "stamp_suppress" in cv_actions or "illumination_clahe" in cv_actions or "color_clahe" in cv_actions
        )
        pass1_img = raw_rgb if did_destructive_rescue else work_img
        if natural_json_mode and pcfg.use_abstention_prompt:
            p1_prompt = NATURAL_JSON_P1_PROMPT_TEMPLATE.format(question=clean_q)
            p1_tag = "qa_nat_json_p1"
        elif open_ended and pcfg.use_abstention_prompt:
            p1_prompt = OPEN_ENDED_P1_PROMPT_TEMPLATE.format(question=clean_q)
            p1_tag = "qa_open_p1"
        elif multi_item and pcfg.use_abstention_prompt:
            p1_prompt = MULTI_ITEM_P1_PROMPT_TEMPLATE.format(question=clean_q)
            p1_tag = "qa_list_p1"
        elif pcfg.use_abstention_prompt:
            p1_prompt = DOCVQA_PROMPT_TEMPLATE.format(question=clean_q)
            p1_tag = "docvqa_p1"
        else:
            p1_prompt = DOCVQA_NAIVE_PROMPT_TEMPLATE.format(question=clean_q)
            p1_tag = "docvqa_naive"
        r1 = self.runner.generate(
            pass1_img,
            p1_prompt,
            max_new_tokens=max_ans_tokens,
            prompt_tag=p1_tag,
        )
        passes += 1
        model_reason1 = ""
        model_status1 = ""
        if natural_json_mode:
            j1 = parse_natural_qa_json(r1.text)
            a1, model_reason1, model_status1 = j1["answer"], j1["reason"], j1["status"]
        else:
            a1 = clean_qa_answer(r1.text, keep_multiline=is_long_form, preserve_newlines=multi_item)

        agree: Optional[float] = None
        chosen_ans = a1
        chosen_reason = model_reason1
        chosen_model_status = model_status1
        chosen_lp = r1.mean_logprob
        a2 = ""
        r2_lp = r1.mean_logprob
        trace = [f"cv:{','.join(cv_actions)}", f"p1:{'ABSTAIN' if is_abstention(a1) else 'read'}"]
        if natural_json_mode:
            trace.append(f"mode:natural_json(model_st={model_status1 or 'unset'})")
        elif open_ended:
            trace.append("mode:open_ended")
        elif multi_item:
            trace.append("mode:multi_item")
        if typo_fixes:
            trace.append(f"typo_fix:{','.join(typo_fixes)}")
        if did_destructive_rescue:
            trace.append("dual_view:orig_vs_rescued")

        if pcfg.use_consensus:
            if natural_json_mode:
                p2_prompt = NATURAL_JSON_P2_PROMPT_TEMPLATE.format(question=clean_q)
                p2_tag = "qa_nat_json_p2"
            elif open_ended:
                p2_prompt = OPEN_ENDED_P2_PROMPT_TEMPLATE.format(question=clean_q)
                p2_tag = "qa_open_p2"
            elif multi_item:
                p2_prompt = MULTI_ITEM_P2_PROMPT_TEMPLATE.format(question=clean_q)
                p2_tag = "qa_list_p2"
            else:
                p2_prompt = DOCVQA_ALT_PROMPT_TEMPLATE.format(question=clean_q)
                p2_tag = "docvqa_p2"
            r2 = self.runner.generate(
                work_img,
                p2_prompt,
                max_new_tokens=max_ans_tokens,
                prompt_tag=p2_tag,
            )
            passes += 1
            if natural_json_mode:
                j2 = parse_natural_qa_json(r2.text)
                a2, model_reason2, model_status2 = j2["answer"], j2["reason"], j2["status"]
            else:
                a2 = clean_qa_answer(r2.text, keep_multiline=is_long_form, preserve_newlines=multi_item)
                model_reason2, model_status2 = "", ""
            r2_lp = r2.mean_logprob
            agree = string_agreement(a1, a2)
            trace.append(f"p2_agree:{agree:.2f}")
            if is_abstention(a1) and not is_abstention(a2):
                chosen_ans = a2
                chosen_lp = r2_lp
                if natural_json_mode:
                    chosen_reason = model_reason2 or chosen_reason
                    chosen_model_status = model_status2 or chosen_model_status
                trace.append("recovered_by_p2")
            else:
                chosen_lp = (r1.mean_logprob + r2_lp) / 2.0
                if natural_json_mode and not chosen_reason and model_reason2:
                    chosen_reason = model_reason2
                # Respect a more cautious self-reported status from Pass 2
                if natural_json_mode and model_status2 in ("send for review", "abstain") and chosen_model_status == "accept":
                    chosen_model_status = model_status2

        # ---- Stage 2C: Targeted OCR 3.0 Crop Re-Read + 2-of-3 Tie-Break Recovery ----
        # Skip single-box cropping on whole-document open-ended descriptions/summaries or multi-item lists.
        abstain_blur_min = self.gate_cfg.get("abstain_blur_threshold", 12.0)
        early_inj, _ = detect_prompt_injection([a1, a2]) if pcfg.use_injection_guard else (False, [])
        needs_qa_reread = (
            pcfg.use_crop_reread
            and not is_long_form
            and not early_inj
            and qreport.blur_score >= abstain_blur_min
            and (
                is_abstention(a1)
                or (pcfg.use_consensus and is_abstention(a2))
                or (agree is not None and agree < pcfg.consensus_trigger)
            )
        )
        if needs_qa_reread:
            if pcfg.use_dynamic_bbox:
                bbox_res = self.runner.generate(
                    work_img,
                    QUESTION_BBOX_PROMPT_TEMPLATE.format(question=clean_q),
                    max_new_tokens=64,
                    prompt_tag="qa_bbox",
                )
                passes += 1
                parsed_box = parse_bbox(bbox_res.text)
            else:
                parsed_box = None

            if parsed_box is not None:
                top, bot, left, right = parsed_box
                trace.append("box:dynamic_bbox")
                if qreport.has_heavy_stamp:
                    crop_img = make_stamp_suppressed_crop(
                        raw_rgb, top, bot, left, right, upscale=pcfg.crop_upscale_factor
                    )
                    rr_tag = "qa_reread_crop_stamp"
                else:
                    crop_img = crop_band(
                        work_img, top, bot, left, right, upscale=pcfg.crop_upscale_factor
                    )
                    rr_tag = "qa_reread_crop"
            else:
                trace.append("box:full_rescued_fallback")
                crop_img = work_img
                rr_tag = "qa_reread_full"

            r3 = self.runner.generate(
                crop_img,
                SINGLE_QA_REREAD_TEMPLATE.format(question=clean_q),
                max_new_tokens=96,
                prompt_tag=rr_tag,
            )
            passes += 1
            a3 = clean_qa_answer(r3.text)
            lp3 = r3.mean_logprob

            if is_abstention(a3):
                trace.append("stage2c:crop_abstain")
            else:
                p2_valid = pcfg.use_consensus and not is_abstention(a2)
                p1_valid = not is_abstention(a1)
                a23 = string_agreement(a2, a3) if p2_valid else 0.0
                a13 = string_agreement(a1, a3) if p1_valid else 0.0

                if p2_valid and a23 >= pcfg.consensus_trigger:
                    chosen_ans = a2 if r2_lp >= lp3 else a3
                    chosen_lp = (r2_lp + lp3) / 2.0
                    agree = a23
                    trace.append(f"stage2c:recovered_2of3_p2_crop({a23:.2f})")
                elif p1_valid and a13 >= pcfg.consensus_trigger:
                    chosen_ans = a1 if r1.mean_logprob >= lp3 else a3
                    chosen_lp = (r1.mean_logprob + lp3) / 2.0
                    agree = a13
                    trace.append(f"stage2c:confirmed_2of3_p1_crop({a13:.2f})")
                elif not p1_valid and not p2_valid:
                    chosen_ans = a3
                    chosen_lp = lp3
                    agree = 0.0
                    trace.append("stage2c:single_crop_candidate")
                else:
                    trace.append("stage2c:unresolved_conflict")

        # Audit-backed rules: verbatim evidence-span grounding + Indic-script numeric-unit risk
        # (Skip exact-line substring check on multi-sentence open-ended summaries or multi-item lists.)
        qa_rules: List[ValidationResult] = []
        evidence_quote = ""
        if verify_evidence and not is_long_form and pcfg.use_gate and not is_abstention(chosen_ans):
            ev_res = self.runner.generate(
                raw_rgb,
                EVIDENCE_VERIFY_PROMPT_TEMPLATE.format(candidate=chosen_ans, question=clean_q),
                max_new_tokens=128,
                prompt_tag="evidence_verify",
            )
            passes += 1
            evidence_quote = ev_res.text.strip()
            ev_ok, ev_msg = verify_verbatim_evidence(chosen_ans, evidence_quote)
            qa_rules.append(ValidationResult("verbatim_evidence", "docvqa_answer", ev_ok, ev_msg))
            trace.append(f"evidence:{'verified' if ev_ok else 'failed'}")

        if pcfg.use_gate and not is_abstention(chosen_ans):
            irisk = detect_indic_script_risk(f"{chosen_ans} {evidence_quote}")
            adj_unit_hit = False
            adj_note = ""
            if (
                verify_evidence
                and not open_ended
                and not irisk["indic_adjacent_to_number"]
                and needs_adjacent_unit_check(clean_q, chosen_ans)
            ):
                adj_res = self.runner.generate(
                    raw_rgb,
                    ADJACENT_UNIT_CHECK_PROMPT_TEMPLATE.format(candidate=chosen_ans),
                    max_new_tokens=64,
                    prompt_tag="adjacent_unit_check",
                )
                passes += 1
                adj_note = adj_res.text.strip()
                adj_unit_hit = detects_adjacent_non_english_unit(adj_note)
                trace.append(f"unit_check:{'flagged' if adj_unit_hit else 'clear'}")

            if irisk["indic_adjacent_to_number"] or adj_unit_hit:
                snippet = f" ({adj_note[:60]})" if adj_note and adj_unit_hit else ""
                qa_rules.append(
                    ValidationResult(
                        "indic_unit_guard",
                        "docvqa_answer",
                        False,
                        f"Non-English/Indic unit label detected near numeric value{snippet}; verify unit manually (e.g., paisa vs rupee).",
                    )
                )
                trace.append("indic_risk:near_number")
            elif float(irisk["indic_char_ratio"]) >= 0.35:
                qa_rules.append(
                    ValidationResult(
                        "indic_density_guard",
                        "docvqa_answer",
                        False,
                        f"High Indic script ratio ({irisk['indic_char_ratio']:.0%}) in evidence; manual check advised.",
                    )
                )
                trace.append("indic_risk:high_density")

        inj_flagged = False
        if pcfg.use_injection_guard:
            inj_blobs = [a1, chosen_ans]
            if run_injection_audit:
                audit_res = self.runner.generate(
                    work_img,
                    INJECTION_AUDIT_PROMPT,
                    max_new_tokens=160,
                    prompt_tag="injection_audit",
                )
                passes += 1
                inj_blobs.append(audit_res.text)
            inj_flagged, _ = detect_prompt_injection(inj_blobs)

        if not pcfg.use_gate:
            native_abs = pcfg.use_abstention_prompt and is_abstention(chosen_ans)
            dec = FieldDecision(
                field="docvqa_answer",
                value="ABSTAIN" if native_abs else chosen_ans,
                status=STATUS_ABSTAIN if native_abs else STATUS_ACCEPT,
                confidence_score=0.2 if native_abs else 1.0,
                mean_logprob=round(chosen_lp, 4),
                consensus_score=agree,
                rules_passed=None,
                injection_flagged=inj_flagged,
                reason="Native Patram abstention." if native_abs else "Gate disabled.",
                recovery_trace=trace,
            )
        else:
            dec = decide_field_status(
                field="docvqa_answer",
                value=chosen_ans,
                mean_logprob=round(chosen_lp, 4),
                consensus_score=agree,
                field_rules=qa_rules,
                injection_flagged=inj_flagged,
                blur_score=qreport.blur_score,
                recovery_trace=trace,
                cfg=self.gate_cfg,
                use_rules=bool(qa_rules),
                use_consensus=pcfg.use_consensus,
                use_injection_guard=pcfg.use_injection_guard,
            )
            # Make refusal/review reasons concrete & human-readable for clerks/auditors
            dec.model_status = chosen_model_status or None
            dec.model_reason = chosen_reason or None

            # Never silently override a model's own self-reported caution ("send for review" / "abstain")
            if natural_json_mode and not dec.injection_flagged:
                if chosen_model_status == "abstain" and dec.status != STATUS_ABSTAIN:
                    dec.status = STATUS_ABSTAIN
                    dec.confidence_score = round(min(dec.confidence_score, 0.25), 4)
                    dec.recovery_trace.append("gate:respected_model_abstain")
                elif chosen_model_status == "send for review" and dec.status == STATUS_ACCEPT:
                    dec.status = STATUS_REVIEW
                    dec.confidence_score = round(min(dec.confidence_score, 0.72), 4)
                    dec.recovery_trace.append("gate:respected_model_review")

            if dec.status != STATUS_ACCEPT:
                if "No verbatim supporting line found on the page (NOT_FOUND)." in dec.reason:
                    dec.reason = dec.reason.replace(
                        "No verbatim supporting line found on the page (NOT_FOUND).",
                        f"Could not confirm an exact printed line (including currency/unit) on the page to back up '{chosen_ans}' — please check manually.",
                    )
                if pcfg.use_consensus and agree is not None and agree < pcfg.consensus_trigger and not dec.injection_flagged:
                    p1_snip = a1[:90] + ("…" if len(a1) > 90 else "")
                    p2_snip = a2[:90] + ("…" if len(a2) > 90 else "")
                    dec.reason += f" [Pass 1: '{p1_snip}' vs. Pass 2: '{p2_snip}']"
            if chosen_reason:
                dec.reason = f"Model: {chosen_reason} | Gate: {dec.reason}"

        return dec, passes, qreport.to_dict()
