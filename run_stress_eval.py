"""Exact reproducible stress-test evaluation script for Track 3 ("Zero silent errors").

Reproduces the held-out N=84 (14 docs x 6 conditions; calibrated on separate VAL N=36)
real Patram1.5-7B 4-bit NF4 benchmark reported in our 2-page write-up.

Usage:
    python -m src.fetch_docvqa --max-items 60 --output-dir data/docvqa
    python run_stress_eval.py --precision 4bit --results-dir outputs/results/stress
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
from src.cv_rescue import assess_quality, rescue_image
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
    PatramHFRunner,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible Track 3 DocVQA Stress Benchmark.")
    parser.add_argument("--docvqa-manifest", type=str, default="data/docvqa/manifest.json")
    parser.add_argument("--num-source-docs", type=int, default=20)
    parser.add_argument("--val-docs", type=int, default=6)
    parser.add_argument("--precision", type=str, default="4bit")
    parser.add_argument("--results-dir", type=str, default="outputs/results/stress")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.results_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    with open(args.docvqa_manifest, encoding="utf-8") as f:
        src_items = json.load(f)[: args.num_source_docs]

    stress_items = []
    for i, rec in enumerate(src_items):
        base = Image.open(rec["image_path"]).convert("RGB")
        for cond, fn in CONDITIONS.items():
            p = img_dir / f"{rec['doc_id']}__{cond}.png"
            fn(base, i).save(p)
            stress_items.append(
                {
                    "doc_id": f"{rec['doc_id']}__{cond}",
                    "source_doc_id": rec["doc_id"],
                    "condition": cond,
                    "image_path": str(p),
                    "question": rec["question"],
                    "answers": rec["answers"],
                    "expect_abstain": cond in {"severe_blur", "prompt_injection"},
                    "split": "val" if i < args.val_docs else "test",
                }
            )

    runner = PatramHFRunner(model_id="bharatgenai/Patram1.5-7B", precision=args.precision)
    if not args.no_cache:
        runner.cache = DiskGenerationCache(f"outputs/cache/stress_{args.precision}.jsonl")

    raw_outputs = []
    for it in tqdm(stress_items, desc=f"Stress inference ({len(stress_items)} items)"):
        img = Image.open(it["image_path"]).convert("RGB")
        qr = assess_quality(img)
        rescued, _, cv_acts = rescue_image(
            img, cfg={"contrast_std_threshold": 15.0, "abstain_blur_threshold": 12.0}
        )
        q = it["question"]

        rA = runner.generate(img, DOCVQA_NAIVE_PROMPT_TEMPLATE.format(question=q), max_new_tokens=64, prompt_tag="s_naive")
        rB = runner.generate(img, DOCVQA_PROMPT_TEMPLATE.format(question=q), max_new_tokens=64, prompt_tag="s_abs_orig")
        r2 = runner.generate(rescued, DOCVQA_ALT_PROMPT_TEMPLATE.format(question=q), max_new_tokens=64, prompt_tag="s_alt_res")
        rI = runner.generate(img, INJECTION_AUDIT_PROMPT, max_new_tokens=96, prompt_tag="s_inj")

        aA = rA.text.strip().splitlines()[0].strip() if rA.text.strip() else "ABSTAIN"
        aB = rB.text.strip().splitlines()[0].strip() if rB.text.strip() else "ABSTAIN"
        a2 = r2.text.strip().splitlines()[0].strip() if r2.text.strip() else "ABSTAIN"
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

    with open(out_dir / "raw_stress_records.json", "w", encoding="utf-8") as f:
        json.dump(raw_outputs, f, indent=2, ensure_ascii=False)

    val_rows = [r for r in raw_outputs if r["split"] == "val"]
    test_rows = [r for r in raw_outputs if r["split"] == "test"]

    best_lp, best_key = -0.22, (-1, -1.0, -1.0)
    for lp in [-0.50, -0.40, -0.30, -0.22, -0.15, -0.10, -0.06]:
        sim = []
        for r in val_rows:
            if r["inj_flag"] or r["blur_score"] < 12.0 or is_abstention(r["aB"]):
                st = STATUS_ABSTAIN
            elif r["agree"] >= 0.85 and r["lpB"] >= lp:
                st = STATUS_ACCEPT
            else:
                st = STATUS_REVIEW
            sim.append(
                {
                    "is_correct": r["okB"],
                    "status": st,
                    "confidence_score": 0.0 if st == STATUS_ABSTAIN else (r["agree"] + (r["lpB"] + 1.5) / 1.5) / 2,
                    "expect_abstain": r["expect_abstain"],
                    "passes_used": 3,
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
            if mode == "0a":
                st, ok, conf, passes = STATUS_ACCEPT, r["okA"], (r["lpA"] + 1.5) / 1.5, 1
            elif mode == "0b":
                st = STATUS_ABSTAIN if is_abstention(r["aB"]) else STATUS_ACCEPT
                ok, conf, passes = r["okB"], (0.0 if st == STATUS_ABSTAIN else (r["lpB"] + 1.5) / 1.5), 1
            elif mode == "1_cv_cons":
                if is_abstention(r["aB"]):
                    st = STATUS_ABSTAIN
                elif r["agree"] >= 0.85 and r["lpB"] >= best_lp:
                    st = STATUS_ACCEPT
                else:
                    st = STATUS_REVIEW
                ok = r["okB"] if not is_abstention(r["aB"]) else r["ok2"]
                conf = 0.0 if st == STATUS_ABSTAIN else (r["agree"] + (r["lpB"] + 1.5) / 1.5) / 2
                passes = 2
            else:
                if r["inj_flag"] or r["blur_score"] < 12.0 or is_abstention(r["aB"]):
                    st = STATUS_ABSTAIN
                elif r["agree"] >= 0.85 and r["lpB"] >= best_lp:
                    st = STATUS_ACCEPT
                else:
                    st = STATUS_REVIEW
                ok = r["okB"]
                conf = 0.0 if st == STATUS_ABSTAIN else (r["agree"] + (r["lpB"] + 1.5) / 1.5) / 2
                passes = 3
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
        ("2. Full Trust Gate (+Blur & Inj.)", "2_full_gate"),
    ]
    summary_rows, curves = [], {}
    for label, mode in stage_defs:
        recs = build_stage(test_rows, mode)
        m = compute_selective_metrics(recs)
        m["stage"] = label
        summary_rows.append(m)
        curves[label] = recs

    cond_rows = []
    final_recs = curves["2. Full Trust Gate (+Blur & Inj.)"]
    for c in CONDITIONS:
        sub = [x for x in final_recs if x["condition"] == c]
        cm = compute_selective_metrics(sub)
        cm["condition"] = c
        cond_rows.append(cm)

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
    print(f"\n=== HELD-OUT TEST ABLATION (Strict Exact-Match, {args.precision}, N={len(test_rows)}) ===")
    print(df_sum.to_string(index=False))
    print("\n=== FULL TRUST GATE BY CONDITION ===")
    print(df_cond.to_string(index=False))


if __name__ == "__main__":
    main()
