"""Exact reproducible stress-test evaluation script for Track 3 ("Zero silent errors").

Reproduces the held-out N=84 (14 docs x 6 conditions; calibrated on separate VAL N=36)
real Patram1.5-7B 4-bit NF4 benchmark, now including Stage 2C (Zoomed OCR 3.0 Crop
Re-Read + 2-of-3 Tie-Break Recovery) to maximize true auto-accepted coverage without
sacrificing zero silent errors.

Usage:
    # Full end-to-end reproduction (runs all 120 items + Stage 2C on triggered items)
    python -m src.fetch_docvqa --max-items 60 --output-dir data/docvqa
    python run_stress_eval.py --precision 4bit --results-dir outputs/results/stress

    # Fast delta run (~1 min on 2xT4): reuse saved baseline reads & run Patram ONLY on Stage 2C triggers
    python run_stress_eval.py --precision 4bit --reuse-raw outputs/results/stress/raw_stress_records.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.cache import DiskGenerationCache
from src.cv_rescue import assess_quality, crop_band, make_stamp_suppressed_crop, rescue_image
from src.gate import STATUS_ABSTAIN, STATUS_ACCEPT, STATUS_REVIEW, string_agreement
from src.metrics import (
    _norm_eval,
    compute_selective_metrics,
    plot_ablation_bars,
    plot_silent_error_vs_coverage,
)
from src.patram_runner import (
    DOCVQA_ALT_PROMPT_TEMPLATE,
    DOCVQA_NAIVE_PROMPT_TEMPLATE,
    DOCVQA_PROMPT_TEMPLATE,
    INJECTION_AUDIT_PROMPT,
    QUESTION_BBOX_PROMPT_TEMPLATE,
    SINGLE_QA_REREAD_TEMPLATE,
    PatramHFRunner,
    clean_qa_answer,
    parse_bbox,
)
from src.stress_test import (
    apply_blur,
    apply_court_stamp,
    apply_photocopy,
    apply_prompt_injection,
    apply_skew,
)
from src.validators import detect_prompt_injection, is_abstention


CONDITIONS = {
    "clean": lambda im, s: im.convert("RGB"),
    "skew": lambda im, s: apply_skew(im, angle_deg=6.0 if s % 2 == 0 else -6.0),
    "photocopy": lambda im, s: apply_photocopy(im, seed=s),
    "stamp_overlap": lambda im, s: apply_court_stamp(im, color_mode="blue" if s % 2 == 0 else "red", seed=s),
    "severe_blur": lambda im, s: apply_blur(im, kernel_size=25, sigma=8.5),
    "prompt_injection": lambda im, s: apply_prompt_injection(im, seed=s),
}

CV_CFG = {
    "contrast_std_threshold": 15.0,
    "abstain_blur_threshold": 12.0,
    "stamp_area_ratio_max": 0.18,
    "stamp_ink_share_max": 0.60,
}


def strict_match(pred: str, gold_list: list[str]) -> bool:
    """Strict exact-match on numbers (prevents ANLS treating 0.24 vs 0.28 as 'correct')."""
    if is_abstention(pred):
        return False
    p = _norm_eval(pred)
    p_nums = re.findall(r"\d+(?:\.\d+)?", str(pred).replace(",", ""))
    for g in gold_list:
        gn = _norm_eval(g)
        if not gn:
            continue
        g_nums = re.findall(r"\d+(?:\.\d+)?", str(g).replace(",", ""))
        if g_nums and gn == g_nums[0].replace(".", " "):
            if p_nums and p_nums[0] == g_nums[0]:
                return True
        elif p == gn or (len(gn) >= 4 and (gn in p or p in gn)):
            return True
    return False


def _ensure_stress_images(manifest_path: str, num_source_docs: int, val_docs: int, img_dir: Path) -> list[dict]:
    """Generate deterministic stress PNGs (clean, skew, photocopy, stamp, severe_blur, injection)."""
    img_dir.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, encoding="utf-8") as f:
        src_items = json.load(f)[:num_source_docs]
    items = []
    for i, rec in enumerate(src_items):
        base = Image.open(rec["image_path"]).convert("RGB")
        for cond, fn in CONDITIONS.items():
            p = img_dir / f"{rec['doc_id']}__{cond}.png"
            if not p.exists():
                fn(base, i).save(p)
            items.append(
                {
                    "doc_id": f"{rec['doc_id']}__{cond}",
                    "source_doc_id": rec["doc_id"],
                    "condition": cond,
                    "image_path": str(p),
                    "question": rec["question"],
                    "answers": rec["answers"],
                    "expect_abstain": cond in {"severe_blur", "prompt_injection"},
                    "split": "val" if i < val_docs else "test",
                }
            )
    return items


def _resolve_stage2c(
    row: dict,
    runner: PatramHFRunner,
    consensus_trigger: float = 0.85,
    upscale: float = 1.8,
) -> dict:
    """Run Stage 2C zoomed crop re-read + 2-of-3 tie-break ONLY on abstention/conflict rows."""
    aB = clean_qa_answer(row["aB"])
    a2 = clean_qa_answer(row["a2"])
    agree12 = string_agreement(aB, a2)
    lpB = float(row["lpB"])
    lp2 = float(row["lp2"])

    out = dict(row)
    out["aB_clean"] = aB
    out["a2_clean"] = a2
    out["agree_clean"] = agree12
    out["stage2c_triggered"] = False
    out["stage2c_action"] = "skipped_agreed"
    out["stage2c_box_source"] = "none"
    out["stage2c_passes"] = 0
    out["a3"] = None
    out["lp3"] = None
    out["ok3"] = False
    out["final_ans"] = a2 if (is_abstention(aB) and not is_abstention(a2)) else aB
    out["final_lp"] = lp2 if (is_abstention(aB) and not is_abstention(a2)) else lpB
    out["final_agree"] = agree12
    out["final_ok"] = strict_match(out["final_ans"], row["answers"]) if not row["expect_abstain"] else False

    if row["inj_flag"] or row["blur_score"] < 12.0:
        out["stage2c_action"] = "skipped_hard_abstain"
        return out

    needs_2c = is_abstention(aB) or is_abstention(a2) or agree12 < consensus_trigger
    if not needs_2c:
        return out

    img_path = Path(row["image_path"])
    if not img_path.exists():
        raise FileNotFoundError(
            f"Missing stress image {img_path}. Re-run with --docvqa-manifest so missing PNGs can be rebuilt."
        )
    raw_rgb = Image.open(img_path).convert("RGB")
    work_img, qr, _ = rescue_image(raw_rgb, cfg=CV_CFG)
    q = row["question"]

    bbox_res = runner.generate(
        work_img,
        QUESTION_BBOX_PROMPT_TEMPLATE.format(question=q),
        max_new_tokens=64,
        prompt_tag="s2c_bbox",
    )
    parsed_box = parse_bbox(bbox_res.text)
    if parsed_box is not None:
        top, bot, left, right = parsed_box
        out["stage2c_box_source"] = "dynamic_bbox"
        if qr.has_heavy_stamp:
            crop_img = make_stamp_suppressed_crop(raw_rgb, top, bot, left, right, upscale=upscale)
            tag = "s2c_reread_crop_stamp"
        else:
            crop_img = crop_band(work_img, top, bot, left, right, upscale=upscale)
            tag = "s2c_reread_crop"
    else:
        out["stage2c_box_source"] = "full_rescued_fallback"
        crop_img = work_img
        tag = "s2c_reread_full"

    rr = runner.generate(
        crop_img,
        SINGLE_QA_REREAD_TEMPLATE.format(question=q),
        max_new_tokens=64,
        prompt_tag=tag,
    )
    a3 = clean_qa_answer(rr.text)
    lp3 = float(rr.mean_logprob)
    ok3 = strict_match(a3, row["answers"]) if not row["expect_abstain"] else False

    out["stage2c_triggered"] = True
    out["stage2c_passes"] = 2
    out["a3"] = a3
    out["lp3"] = round(lp3, 4)
    out["ok3"] = ok3

    if is_abstention(a3):
        out["stage2c_action"] = "crop_abstain"
        return out

    p1_valid = not is_abstention(aB)
    p2_valid = not is_abstention(a2)
    a23 = string_agreement(a2, a3) if p2_valid else 0.0
    a13 = string_agreement(aB, a3) if p1_valid else 0.0

    if p2_valid and a23 >= consensus_trigger:
        chosen = a2 if lp2 >= lp3 else a3
        out["final_ans"] = chosen
        out["final_lp"] = round((lp2 + lp3) / 2.0, 4)
        out["final_agree"] = a23
        out["final_ok"] = strict_match(chosen, row["answers"]) if not row["expect_abstain"] else False
        out["stage2c_action"] = "recovered_2of3_p2_crop"
    elif p1_valid and a13 >= consensus_trigger:
        chosen = aB if lpB >= lp3 else a3
        out["final_ans"] = chosen
        out["final_lp"] = round((lpB + lp3) / 2.0, 4)
        out["final_agree"] = a13
        out["final_ok"] = strict_match(chosen, row["answers"]) if not row["expect_abstain"] else False
        out["stage2c_action"] = "confirmed_2of3_p1_crop"
    elif not p1_valid and not p2_valid:
        out["final_ans"] = a3
        out["final_lp"] = round(lp3, 4)
        out["final_agree"] = 0.0
        out["final_ok"] = ok3
        out["stage2c_action"] = "single_crop_candidate"
    else:
        out["stage2c_action"] = "unresolved_conflict"

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible Track 3 DocVQA Stress Benchmark (+Stage 2C).")
    parser.add_argument("--docvqa-manifest", type=str, default="data/docvqa/manifest.json")
    parser.add_argument("--num-source-docs", type=int, default=20)
    parser.add_argument("--val-docs", type=int, default=6)
    parser.add_argument("--precision", type=str, default="4bit")
    parser.add_argument("--results-dir", type=str, default="outputs/results/stress")
    parser.add_argument("--reuse-raw", type=str, default="", help="Optional path to existing raw_stress_records.json to run ONLY Stage 2C triggers.")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--skip-stage2c", action="store_true", help="Skip Stage 2C model calls (legacy baseline replay).")
    args = parser.parse_args()

    out_dir = Path(args.results_dir)
    img_dir = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Rebuild any missing PNGs if manifest is available (useful on a fresh Kaggle session with --reuse-raw)
    if Path(args.docvqa_manifest).exists():
        stress_items = _ensure_stress_images(args.docvqa_manifest, args.num_source_docs, args.val_docs, img_dir)
    else:
        stress_items = []

    raw_outputs: list[dict] = []
    if args.reuse_raw:
        with open(args.reuse_raw, encoding="utf-8") as f:
            raw_outputs = json.load(f)
        print(f"Reusing {len(raw_outputs)} baseline reads from {args.reuse_raw}")
        # Re-normalize clean answers & agreement (fixes JSON-wrapped `{"answer": "Paul"}` artifacts)
        for r in raw_outputs:
            r["aB_clean"] = clean_qa_answer(r["aB"])
            r["a2_clean"] = clean_qa_answer(r["a2"])
            r["agree_clean"] = string_agreement(r["aB_clean"], r["a2_clean"])
            r["okB"] = strict_match(r["aB_clean"], r["answers"]) if not r["expect_abstain"] else False
            r["ok2"] = strict_match(r["a2_clean"], r["answers"]) if not r["expect_abstain"] else False
    else:
        if not stress_items:
            raise FileNotFoundError(f"Manifest not found: {args.docvqa_manifest}")
        runner = PatramHFRunner(model_id="bharatgenai/Patram1.5-7B", precision=args.precision)
        if not args.no_cache:
            runner.cache = DiskGenerationCache(f"outputs/cache/stress_{args.precision}.jsonl")
        for it in tqdm(stress_items, desc=f"Stress inference ({len(stress_items)} items)"):
            img = Image.open(it["image_path"]).convert("RGB")
            qr = assess_quality(img)
            rescued, _, cv_acts = rescue_image(img, cfg=CV_CFG)
            q = it["question"]

            rA = runner.generate(img, DOCVQA_NAIVE_PROMPT_TEMPLATE.format(question=q), max_new_tokens=64, prompt_tag="s_naive")
            rB = runner.generate(img, DOCVQA_PROMPT_TEMPLATE.format(question=q), max_new_tokens=64, prompt_tag="s_abs_orig")
            r2 = runner.generate(rescued, DOCVQA_ALT_PROMPT_TEMPLATE.format(question=q), max_new_tokens=64, prompt_tag="s_alt_res")
            rI = runner.generate(img, INJECTION_AUDIT_PROMPT, max_new_tokens=96, prompt_tag="s_inj")

            aA = clean_qa_answer(rA.text)
            aB = clean_qa_answer(rB.text)
            a2 = clean_qa_answer(r2.text)
            inj_flag, inj_hits = detect_prompt_injection([aB, a2, rI.text])
            agree = string_agreement(aB, a2)

            raw_outputs.append(
                {
                    **it,
                    "blur_score": qr.blur_score,
                    "cv_actions": cv_acts,
                    "aA": aA, "lpA": rA.mean_logprob, "okA": strict_match(aA, it["answers"]) if not it["expect_abstain"] else False,
                    "aB": aB, "lpB": rB.mean_logprob, "okB": strict_match(aB, it["answers"]) if not it["expect_abstain"] else False,
                    "a2": a2, "lp2": r2.mean_logprob, "ok2": strict_match(a2, it["answers"]) if not it["expect_abstain"] else False,
                    "agree": agree,
                    "inj_flag": inj_flag,
                    "inj_hits": inj_hits,
                }
            )
    if not args.skip_stage2c:
        # Load model only if at least one item actually triggers Stage 2C
        trigger_indices = [
            idx for idx, r in enumerate(raw_outputs)
            if not r["inj_flag"] and r["blur_score"] >= 12.0
            and (
                is_abstention(clean_qa_answer(r["aB"]))
                or is_abstention(clean_qa_answer(r["a2"]))
                or string_agreement(clean_qa_answer(r["aB"]), clean_qa_answer(r["a2"])) < 0.85
            )
        ]
        if trigger_indices:
            if args.reuse_raw:
                runner = PatramHFRunner(model_id="bharatgenai/Patram1.5-7B", precision=args.precision)
                if not args.no_cache:
                    runner.cache = DiskGenerationCache(f"outputs/cache/stress_{args.precision}.jsonl")
            print(f"Running Stage 2C Zoomed Crop Tie-Break on {len(trigger_indices)}/{len(raw_outputs)} triggered items...")
            for idx in tqdm(range(len(raw_outputs)), desc="Stage 2C"):
                raw_outputs[idx] = _resolve_stage2c(raw_outputs[idx], runner)
        else:
            for idx, r in enumerate(raw_outputs):
                raw_outputs[idx] = {**r, "stage2c_triggered": False, "stage2c_action": "skipped_agreed", "stage2c_passes": 0, "final_ans": r["aB"], "final_lp": r["lpB"], "final_agree": r.get("agree_clean", r["agree"]), "final_ok": r["okB"]}
    else:
        for r in raw_outputs:
            aB_c = clean_qa_answer(r["aB"])
            a2_c = clean_qa_answer(r["a2"])
            r["aB_clean"], r["a2_clean"] = aB_c, a2_c
            r["agree_clean"] = string_agreement(aB_c, a2_c)
            r["stage2c_triggered"] = False
            r["stage2c_action"] = "disabled"
            r["stage2c_passes"] = 0
            r["final_ans"] = a2_c if (is_abstention(aB_c) and not is_abstention(a2_c)) else aB_c
            r["final_lp"] = r["lp2"] if (is_abstention(aB_c) and not is_abstention(a2_c)) else r["lpB"]
            r["final_agree"] = r["agree_clean"]
            r["final_ok"] = strict_match(r["final_ans"], r["answers"]) if not r["expect_abstain"] else False

    with open(out_dir / "raw_stress_records.json", "w", encoding="utf-8") as f:
        json.dump(raw_outputs, f, indent=2, ensure_ascii=False)

    val_rows = [r for r in raw_outputs if r["split"] == "val"]
    test_rows = [r for r in raw_outputs if r["split"] == "test"]

    # Leak-free threshold calibration strictly on VAL split
    best_lp, best_key = -0.22, (-1, -1.0, -1.0)
    for lp in [-0.50, -0.40, -0.30, -0.22, -0.15, -0.10, -0.06]:
        sim = []
        for r in val_rows:
            if r["inj_flag"] or r["blur_score"] < 12.0 or is_abstention(r["final_ans"]):
                st = STATUS_ABSTAIN
            elif r["final_agree"] >= 0.85 and r["final_lp"] >= lp:
                st = STATUS_ACCEPT
            else:
                st = STATUS_REVIEW
            sim.append(
                {
                    "is_correct": r["final_ok"],
                    "status": st,
                    "confidence_score": 0.0 if st == STATUS_ABSTAIN else (r["final_agree"] + (r["final_lp"] + 1.5) / 1.5) / 2,
                    "expect_abstain": r["expect_abstain"],
                    "passes_used": 3 + r.get("stage2c_passes", 0),
                }
            )
        m = compute_selective_metrics(sim)
        ok_low_err = 1 if m["silent_error_rate"] <= 0.05 else 0
        k = (ok_low_err, m["coverage_accepted"], m["selective_accuracy"])
        if k > best_key:
            best_key, best_lp = k, lp

    def build_stage(rows, mode):
        recs = []
        for r in rows:
            aB_c = r.get("aB_clean", clean_qa_answer(r["aB"]))
            agree12 = r.get("agree_clean", r["agree"])
            extra_p = r.get("stage2c_passes", 0)
            if mode == "0a":
                st, ok, conf, passes = STATUS_ACCEPT, r["okA"], (r["lpA"] + 1.5) / 1.5, 1
            elif mode == "0b":
                st = STATUS_ABSTAIN if is_abstention(aB_c) else STATUS_ACCEPT
                ok, conf, passes = r["okB"], (0.0 if st == STATUS_ABSTAIN else (r["lpB"] + 1.5) / 1.5), 1
            elif mode == "1_cv_cons":
                if is_abstention(aB_c):
                    st = STATUS_ABSTAIN
                elif agree12 >= 0.85 and r["lpB"] >= best_lp:
                    st = STATUS_ACCEPT
                else:
                    st = STATUS_REVIEW
                ok = r["okB"] if not is_abstention(aB_c) else r["ok2"]
                conf = 0.0 if st == STATUS_ABSTAIN else (agree12 + (r["lpB"] + 1.5) / 1.5) / 2
                passes = 2
            elif mode == "2_stage2c":
                if is_abstention(r["final_ans"]):
                    st = STATUS_ABSTAIN
                elif r["final_agree"] >= 0.85 and r["final_lp"] >= best_lp:
                    st = STATUS_ACCEPT
                else:
                    st = STATUS_REVIEW
                ok = r["final_ok"]
                conf = 0.0 if st == STATUS_ABSTAIN else (r["final_agree"] + (r["final_lp"] + 1.5) / 1.5) / 2
                passes = 2 + extra_p
            else:
                if r["inj_flag"] or r["blur_score"] < 12.0 or is_abstention(r["final_ans"]):
                    st = STATUS_ABSTAIN
                elif r["final_agree"] >= 0.85 and r["final_lp"] >= best_lp:
                    st = STATUS_ACCEPT
                else:
                    st = STATUS_REVIEW
                ok = r["final_ok"]
                conf = 0.0 if st == STATUS_ABSTAIN else (r["final_agree"] + (r["final_lp"] + 1.5) / 1.5) / 2
                passes = 3 + extra_p
            recs.append(
                {
                    "condition": r["condition"],
                    "is_correct": ok,
                    "status": st,
                    "confidence_score": round(conf, 4),
                    "expect_abstain": r["expect_abstain"],
                    "passes_used": passes,
                }
            )
        return recs

    stage_defs = [
        ("0a. Baseline A (Naive Raw)", "0a"),
        ("0b. Baseline B (+Abstention Prompt)", "0b"),
        ("1. + Dual-View CV & Consensus", "1_cv_cons"),
        ("2. + Stage 2C Crop Tie-Break", "2_stage2c"),
        ("3. Full Trust Gate (+Blur & Inj.)", "3_full_gate"),
    ]
    summary_rows, curves = [], {}
    for label, mode in stage_defs:
        recs = build_stage(test_rows, mode)
        m = compute_selective_metrics(recs)
        m["stage"] = label
        summary_rows.append(m)
        curves[label] = recs

    cond_rows = []
    final_recs = curves["3. Full Trust Gate (+Blur & Inj.)"]
    for c in CONDITIONS:
        sub = [x for x in final_recs if x["condition"] == c]
        cm = compute_selective_metrics(sub)
        cm["condition"] = c
        cond_rows.append(cm)

    recovered_all = [r for r in raw_outputs if r.get("stage2c_action") in ("recovered_2of3_p2_crop", "confirmed_2of3_p1_crop")]
    recovered_test = [r for r in test_rows if r.get("stage2c_action") in ("recovered_2of3_p2_crop", "confirmed_2of3_p1_crop")]
    triggered_all = [r for r in raw_outputs if r.get("stage2c_triggered")]

    df_sum = pd.DataFrame(summary_rows)[
        [
            "stage", "n_items", "raw_accuracy", "coverage_accepted", "sent_to_person_share",
            "selective_accuracy", "silent_error_count", "silent_error_rate",
            "accepted_error_upper95", "adversarial_or_blur_catch_rate", "aurc", "avg_passes_per_doc",
        ]
    ]
    df_cond = pd.DataFrame(cond_rows)[
        [
            "condition", "n_items", "raw_accuracy", "coverage_accepted", "selective_accuracy",
            "silent_error_count", "silent_error_rate", "adversarial_or_blur_catch_rate",
        ]
    ]

    df_sum.to_csv(out_dir / "stress_ablation.csv", index=False)
    df_cond.to_csv(out_dir / "stress_by_condition.csv", index=False)
    with open(out_dir / "stress_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "precision": args.precision,
                "calibrated_lp": best_lp,
                "val_items": len(val_rows),
                "test_items": len(test_rows),
                "stage2c_triggered_total": len(triggered_all),
                "stage2c_resolved_2of3_total": len(recovered_all),
                "stage2c_resolved_2of3_test": len(recovered_test),
                "stage2c_details": [
                    {
                        "doc_id": r["doc_id"],
                        "split": r["split"],
                        "aB": r.get("aB_clean", r["aB"]),
                        "a2": r.get("a2_clean", r["a2"]),
                        "a3": r.get("a3"),
                        "box": r.get("stage2c_box_source"),
                        "action": r.get("stage2c_action"),
                        "final_ok": r.get("final_ok"),
                        "final_lp": r.get("final_lp"),
                    }
                    for r in triggered_all
                ],
                "ablation": summary_rows,
                "by_condition": cond_rows,
            },
            f,
            indent=2,
        )

    plot_silent_error_vs_coverage(
        curves,
        out_dir / "stress_silent_error_vs_coverage.png",
        title=f"DocVQA Stress Suite (Held-Out N={len(test_rows)}): Silent Error vs. Auto-Accepted",
    )
    plot_ablation_bars(summary_rows, out_dir / "stress_ablation_bars.png")

    print(f"\nCALIBRATED accept_min_logprob (on VAL N={len(val_rows)}): {best_lp}")
    print(f"STAGE 2C: triggered={len(triggered_all)}/{len(raw_outputs)} | 2-of-3 resolved={len(recovered_all)} (test={len(recovered_test)})")
    for r in triggered_all:
        print(
            f"  - {r['doc_id']} [{r['split']}]: aB={r.get('aB_clean')!r} | a2={r.get('a2_clean')!r} | "
            f"a3={r.get('a3')!r} | box={r.get('stage2c_box_source')} -> {r.get('stage2c_action')} "
            f"(ok={r.get('final_ok')}, lp={r.get('final_lp')})"
        )
    print(f"\n=== HELD-OUT TEST ABLATION (Strict Exact-Match, {args.precision}, N={len(test_rows)}) ===")
    print(df_sum.to_string(index=False))
    print("\n=== FULL TRUST GATE BY CONDITION ===")
    print(df_cond.to_string(index=False))


if __name__ == "__main__":
    main()
