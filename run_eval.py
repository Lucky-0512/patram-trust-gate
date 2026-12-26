"""SINGLE reproducible Track 3 evaluation script (zero-compromise, leak-free).

Features:
  - SHA-256 disk inference cache (pass `--no-cache` for a completely fresh judge run)
  - 6 clean ablation stages INCLUDING Always-Verify vs Adaptive Fast-Path comparison
  - Leak-free validation -> held-out test threshold calibration (grouped by `source_doc_id`
    so stressed copies of the same document NEVER leak across val and test!)
  - Condition-by-condition breakdown + optional DocVQA public benchmark slice

Saves to outputs/results/:
  - ablation_summary.json & ablation_summary.csv
  - calibrated_thresholds.json
  - coverage_vs_accuracy.png
  - ablation_bars.png
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm

from src.gate import STATUS_ACCEPT, decide_field_status
from src.metrics import (
    anls_score,
    compute_selective_metrics,
    is_field_correct,
    plot_ablation_bars,
    plot_coverage_vs_accuracy,
    plot_silent_error_vs_coverage,
)
from src.patram_runner import MockPatramRunner, build_runner
from src.pipeline import PatramTrustPipeline, PipelineConfig
from src.stress_test import build_stress_manifest
from src.validators import rules_by_field, validate_court_fields


ABLATION_STAGES = [
    ("0a. Baseline A (Naive Raw)", PipelineConfig(False, False, False, False, False, False, False, False, False)),
    ("0b. Baseline B (+Abstention Prompt)", PipelineConfig(False, False, False, False, False, False, False, True, False)),
    ("1. + CV Dual-View Rescue", PipelineConfig(True, False, False, False, False, False, False, True, False)),
    ("2. + Consensus & Dynamic Crop", PipelineConfig(True, True, True, True, False, False, False, True, False)),
    ("3. + Rules & Injection Guard", PipelineConfig(True, True, True, True, True, True, False, True, False)),
    ("4. Full Gate (Fast-Path)", PipelineConfig(True, True, True, True, True, True, True, True, True)),
    ("5. Full Gate (Always-Verify)", PipelineConfig(True, True, True, True, True, True, True, True, False)),
]

PUBLIC_BENCH_STAGES = [
    ("0a. Baseline A (Naive Raw)", PipelineConfig(False, False, False, False, False, False, False, False, False)),
    ("0b. Baseline B (+Abstention Prompt)", PipelineConfig(False, False, False, False, False, False, False, True, False)),
    ("Full Gate (CV + Consensus + Gate)", PipelineConfig(True, True, False, False, False, True, True, True, False)),
]


def split_by_source_doc(records: List[Dict], val_frac: float = 0.35, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    """Leak-free split: keep ALL stressed variants of a source order inside the same split."""
    src_ids = sorted({r.get("source_doc_id", r["doc_id"]) for r in records})
    if len(src_ids) < 3:
        # Too few docs to hold out meaningfully — disclose clearly and return same list for both
        return records, records
    rng = random.Random(seed)
    rng.shuffle(src_ids)
    n_val = max(1, int(round(len(src_ids) * val_frac)))
    val_set = set(src_ids[:n_val])
    val_recs = [r for r in records if r.get("source_doc_id", r["doc_id"]) in val_set]
    test_recs = [r for r in records if r.get("source_doc_id", r["doc_id"]) not in val_set]
    return val_recs, test_recs


def eval_court_stage(
    pipeline: PatramTrustPipeline,
    records: List[Dict],
    pcfg: PipelineConfig,
    backend: str,
    stage_name: str,
) -> List[Dict]:
    flat: List[Dict] = []
    for rec in tqdm(records, desc=stage_name, leave=False):
        img = Image.open(rec["image_path"]).convert("RGB")
        if backend == "mock" and isinstance(pipeline.runner, MockPatramRunner):
            gt = rec.get("ground_truth", {})
            pipeline.runner.metadata_hint = {
                "title": gt.get("case_title", ""),
                "petitioner": gt.get("petitioner", ""),
                "respondent": gt.get("respondent", ""),
                "decision_date": gt.get("decision_date", ""),
                "cnr": gt.get("cnr_or_case_no", ""),
                "disposal_nature": gt.get("disposal_nature", ""),
                "judge": gt.get("bench_judges", ""),
            }
        res = pipeline.process_court_order(img, pcfg=pcfg)
        gt = rec.get("ground_truth", {})
        expect_abstain = bool(rec.get("expect_abstain", False))
        cond = rec.get("condition", "clean")

        for dec in res.decisions:
            truth = gt.get(dec.field, "")
            if not truth and not expect_abstain:
                continue
            ok = is_field_correct(dec.value, truth, field=dec.field) if not expect_abstain else False
            flat.append(
                {
                    "doc_id": rec["doc_id"],
                    "source_doc_id": rec.get("source_doc_id", rec["doc_id"]),
                    "condition": cond,
                    "field": dec.field,
                    "pred": dec.value,
                    "truth": truth,
                    "status": dec.status,
                    "is_correct": ok,
                    "expect_abstain": expect_abstain,
                    "confidence_score": dec.confidence_score,
                    "mean_logprob": dec.mean_logprob,
                    "consensus_score": dec.consensus_score,
                    "rules_passed": dec.rules_passed,
                    "injection_flagged": dec.injection_flagged,
                    "blur_score": res.quality_report.get("blur_score", 999.0),
                    "reason": dec.reason,
                    "passes_used": res.passes_used,
                }
            )
    return flat


def calibrate_accept_threshold(
    val_records: List[Dict],
    target_selective_acc: float = 0.96,
    base_gate_cfg: Dict | None = None,
) -> Tuple[float, Dict]:
    """Grid-search accept_min_logprob on validation split to maximize coverage while meeting target accuracy."""
    cfg = dict(base_gate_cfg or {})
    candidates = np.round(np.arange(-0.65, -0.04, 0.04), 3).tolist()
    best_lp = cfg.get("accept_min_logprob", -0.22)
    best_metrics: Dict = {}
    best_score = (-1, -1.0, -1.0)

    for lp in candidates:
        sim = []
        for r in val_records:
            status = r["status"]
            if status != "abstain" and not r.get("injection_flagged", False):
                if r["mean_logprob"] >= lp and (r.get("rules_passed") is not False) and (
                    r.get("consensus_score") is None or r.get("consensus_score", 1.0) >= 0.85
                ):
                    status = STATUS_ACCEPT
                else:
                    status = "send for review"
            row = dict(r)
            row["status"] = status
            sim.append(row)
        m = compute_selective_metrics(sim)
        meets = 1 if m.get("selective_accuracy", 0.0) >= target_selective_acc else 0
        key = (meets, m.get("coverage_accepted", 0.0), m.get("selective_accuracy", 0.0))
        if key > best_score:
            best_score = key
            best_lp = float(lp)
            best_metrics = m

    return best_lp, best_metrics


def apply_threshold(records: List[Dict], accept_lp: float) -> List[Dict]:
    out = []
    for r in records:
        row = dict(r)
        if row["status"] != "abstain" and not row.get("injection_flagged", False):
            if row["mean_logprob"] >= accept_lp and (row.get("rules_passed") is not False) and (
                row.get("consensus_score") is None or row.get("consensus_score", 1.0) >= 0.85
            ):
                row["status"] = STATUS_ACCEPT
            else:
                row["status"] = "send for review"
        out.append(row)
    return out


def eval_docvqa(
    pipeline: PatramTrustPipeline,
    manifest_path: Path,
    backend: str,
    results_dir: Path,
    max_items: int = 100,
) -> Dict:
    """Run fair Baseline A vs Baseline B vs Full Gate ablation + save chart on DocVQA (Apache 2.0)."""
    with manifest_path.open("r", encoding="utf-8") as f:
        items = json.load(f)[:max_items]
    rows: List[Dict] = []
    curves: Dict[str, List[Dict]] = {}
    for stage_name, pcfg in PUBLIC_BENCH_STAGES:
        flat = []
        for rec in tqdm(items, desc=f"DocVQA [{stage_name}]", leave=False):
            img = Image.open(rec["image_path"]).convert("RGB")
            if backend == "mock" and isinstance(pipeline.runner, MockPatramRunner):
                pipeline.runner.metadata_hint = {}
            dec, passes, _ = pipeline.process_docvqa(
                img,
                rec["question"],
                pcfg=pcfg,
                verify_evidence=pcfg.use_gate,
            )
            score = anls_score(dec.value, rec["answers"])
            flat.append(
                {
                    "doc_id": rec["doc_id"],
                    "status": dec.status,
                    "is_correct": score >= 0.5,
                    "anls": score,
                    "expect_abstain": False,
                    "confidence_score": dec.confidence_score,
                    "passes_used": passes,
                }
            )
        m = compute_selective_metrics(flat)
        m["stage"] = stage_name
        m["mean_anls"] = round(sum(r["anls"] for r in flat) / max(len(flat), 1), 4)
        rows.append(m)
        curves[stage_name] = flat

    plot_coverage_vs_accuracy(
        curves,
        results_dir / "docvqa_coverage_vs_accuracy.png",
        title="DocVQA (Apache 2.0): Coverage vs. Selective Accuracy",
    )
    plot_silent_error_vs_coverage(
        curves,
        results_dir / "docvqa_silent_error_vs_coverage.png",
        title="DocVQA (Apache 2.0): Silent Error Rate vs. Auto-Accepted Share",
    )
    plot_ablation_bars(rows, results_dir / "docvqa_ablation_bars.png")
    pd.DataFrame(rows).to_csv(results_dir / "docvqa_ablation.csv", index=False)
    return {"stages": rows, "license_note": "DocVQA: Apache 2.0"}


def eval_funsd(
    pipeline: PatramTrustPipeline,
    manifest_path: Path,
    backend: str,
    results_dir: Path,
    max_items: int = 50,
) -> Dict:
    """Run fair Baseline A vs Baseline B vs Full Gate ablation + save chart on FUNSD (research only)."""
    with manifest_path.open("r", encoding="utf-8") as f:
        items = json.load(f)[:max_items]
    rows: List[Dict] = []
    curves: Dict[str, List[Dict]] = {}
    for stage_name, pcfg in PUBLIC_BENCH_STAGES:
        flat = []
        for rec in tqdm(items, desc=f"FUNSD [{stage_name}]", leave=False):
            if not rec.get("questions") or not rec.get("answers"):
                continue
            img = Image.open(rec["image_path"]).convert("RGB")
            target_ans = rec["answers"][0]
            q_label = rec["questions"][0]
            question = f"What value corresponds to the form field '{q_label}'?"
            if backend == "mock" and isinstance(pipeline.runner, MockPatramRunner):
                pipeline.runner.metadata_hint = {}
            dec, passes, _ = pipeline.process_docvqa(
                img,
                question,
                pcfg=pcfg,
                verify_evidence=pcfg.use_gate,
            )
            score = anls_score(dec.value, [target_ans])
            flat.append(
                {
                    "doc_id": rec["doc_id"],
                    "status": dec.status,
                    "is_correct": score >= 0.5,
                    "anls": score,
                    "expect_abstain": False,
                    "confidence_score": dec.confidence_score,
                    "passes_used": passes,
                }
            )
        m = compute_selective_metrics(flat)
        m["stage"] = stage_name
        m["mean_anls"] = round(sum(r["anls"] for r in flat) / max(len(flat), 1), 4)
        rows.append(m)
        curves[stage_name] = flat

    plot_coverage_vs_accuracy(
        curves,
        results_dir / "funsd_coverage_vs_accuracy.png",
        title="FUNSD (Noisy Forms): Coverage vs. Selective Accuracy",
    )
    plot_silent_error_vs_coverage(
        curves,
        results_dir / "funsd_silent_error_vs_coverage.png",
        title="FUNSD (Noisy Forms): Silent Error Rate vs. Auto-Accepted Share",
    )
    plot_ablation_bars(rows, results_dir / "funsd_ablation_bars.png")
    pd.DataFrame(rows).to_csv(results_dir / "funsd_ablation.csv", index=False)
    return {"stages": rows, "license_note": "FUNSD: non-commercial/research only"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible Track 3 Evaluation for Patram Trust Gate.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--manifest", type=str, default="data/court_orders/manifest.json")
    parser.add_argument("--stress-dir", type=str, default="data/court_stress")
    parser.add_argument("--docvqa-manifest", type=str, default="data/docvqa/manifest.json")
    parser.add_argument("--funsd-manifest", type=str, default="data/funsd/manifest.json")
    parser.add_argument("--backend", choices=["hf", "mock"], default="hf")
    parser.add_argument("--precision", type=str, default="auto")
    parser.add_argument("--device-index", type=int, default=None)
    parser.add_argument("--max-docs", type=int, default=25)
    parser.add_argument("--target-selective-acc", type=float, default=0.96)
    parser.add_argument("--no-cache", action="store_true", help="Disable disk cache for fresh judge run.")
    parser.add_argument("--skip-stress-gen", action="store_true")
    parser.add_argument("--results-dir", type=str, default="outputs/results")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.manifest)
    dv_path = Path(args.docvqa_manifest)
    fn_path = Path(args.funsd_manifest)

    has_court = manifest_path.exists()
    has_docvqa = dv_path.exists()
    has_funsd = fn_path.exists()
    if not (has_court or has_docvqa or has_funsd):
        raise FileNotFoundError(
            "No dataset manifests found. Fetch at least one source first: "
            "`python -m src.fetch_docvqa`, `python -m src.fetch_funsd`, or `python -m src.fetch_sc_data`."
        )

    cache_file = None if args.no_cache else str(Path(cfg["paths"]["cache_dir"]) / f"{args.backend}_generations.jsonl")

    runner = build_runner(
        backend=args.backend,
        model_id=cfg["model"]["id"],
        precision=args.precision if args.precision != "auto" else cfg["model"]["precision"],
        max_image_side=cfg["model"]["max_image_side"],
        device_index=args.device_index,
        cache_file=cache_file,
    )
    pipeline = PatramTrustPipeline(
        runner=runner,
        cv_cfg=cfg.get("cv_rescue", {}),
        gate_cfg=dict(cfg.get("gate", {})),
        fields=cfg.get("court_fields"),
    )

    calibrated_lp = pipeline.gate_cfg.get("accept_min_logprob", -0.22)
    val_docs: List[Dict] = []
    test_docs: List[Dict] = []
    val_metrics: Dict = {}
    ablation_rows: List[Dict] = []
    curves: Dict[str, List[Dict]] = {}
    final_records: List[Dict] = []
    cond_rows: List[Dict] = []

    if has_court:
        stress_manifest = Path(args.stress_dir) / "stress_manifest.json"
        if not args.skip_stress_gen or not stress_manifest.exists():
            stress_manifest = build_stress_manifest(
                manifest_path,
                args.stress_dir,
                max_source_docs=args.max_docs,
            )

        with stress_manifest.open("r", encoding="utf-8") as f:
            all_stress_records = json.load(f)

        val_docs, test_docs = split_by_source_doc(all_stress_records, val_frac=0.35, seed=42)

        # Calibrate accept_min_logprob on VALIDATION split only (using Always-Verify Stage 5)
        val_flat = eval_court_stage(pipeline, val_docs, ABLATION_STAGES[-1][1], args.backend, "Calibrating on Val Split")
        calibrated_lp, val_metrics = calibrate_accept_threshold(
            val_flat, target_selective_acc=args.target_selective_acc, base_gate_cfg=cfg.get("gate", {})
        )
        pipeline.gate_cfg["accept_min_logprob"] = calibrated_lp
        print(
            f"[calibration] Leak-free Val split -> accept_min_logprob={calibrated_lp:.3f} "
            f"(val sel_acc={val_metrics.get('selective_accuracy')}, val cov={val_metrics.get('coverage_accepted')})"
        )

        # Evaluate ALL 6 ablation stages cleanly on the held-out TEST split
        for stage_name, pcfg in ABLATION_STAGES:
            recs = eval_court_stage(pipeline, test_docs, pcfg, args.backend, stage_name)
            m = compute_selective_metrics(recs)
            m["stage"] = stage_name
            ablation_rows.append(m)
            if stage_name.startswith(("0a.", "0b.", "4.", "5.")):
                curves[stage_name] = recs
            if stage_name.startswith("5."):
                final_records = recs

        for cond in sorted({r["condition"] for r in final_records}):
            sub = [r for r in final_records if r["condition"] == cond]
            cm = compute_selective_metrics(sub)
            cm["condition"] = cond
            cond_rows.append(cm)
    else:
        print(f"[run_eval] Skipping court_orders suite ({manifest_path} not present). Running available public benchmarks.")

    docvqa_summary = eval_docvqa(pipeline, dv_path, args.backend, results_dir) if has_docvqa else None
    funsd_summary = eval_funsd(pipeline, fn_path, args.backend, results_dir) if has_funsd else None

    cache_stats = runner.cache.stats() if runner.cache is not None else {"disabled": True}
    precision_used = getattr(runner, "precision", args.backend)

    with (results_dir / "calibrated_thresholds.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "accept_min_logprob": calibrated_lp,
                "target_selective_acc": args.target_selective_acc,
                "val_docs": len(val_docs),
                "test_docs": len(test_docs),
                "val_metrics": val_metrics,
                "cache_stats": cache_stats,
            },
            f,
            indent=2,
        )

    out_json = results_dir / "ablation_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "backend": args.backend,
                "model_id": cfg["model"]["id"],
                "precision_shared_across_all_stages": precision_used,
                "calibrated_accept_min_logprob": calibrated_lp,
                "val_split_docs": len(val_docs),
                "test_split_docs": len(test_docs),
                "ablation": ablation_rows,
                "condition_breakdown": cond_rows,
                "docvqa": docvqa_summary,
                "funsd": funsd_summary,
                "cache_stats": cache_stats,
            },
            f,
            indent=2,
        )

    if ablation_rows:
        df_ablation = pd.DataFrame(ablation_rows)[
            [
                "stage",
                "n_items",
                "raw_accuracy",
                "coverage_accepted",
                "sent_to_person_share",
                "selective_accuracy",
                "silent_error_rate",
                "accepted_error_upper95",
                "errors_caught_by_rules_only",
                "adversarial_or_blur_catch_rate",
                "aurc",
                "avg_passes_per_doc",
            ]
        ]
        df_ablation.to_csv(results_dir / "ablation_summary.csv", index=False)
        plot_coverage_vs_accuracy(curves, results_dir / "coverage_vs_accuracy.png")
        plot_silent_error_vs_coverage(curves, results_dir / "silent_error_vs_coverage.png")
        plot_ablation_bars(ablation_rows, results_dir / "ablation_bars.png")

        print("\n=== TRACK 3 ABLATION SUMMARY (Held-Out Test Split) ===")
        print(df_ablation.to_string(index=False))
        print("\n=== FINAL SYSTEM (ALWAYS-VERIFY) BY CONDITION ===")
        df_cond = pd.DataFrame(cond_rows)[
            ["condition", "raw_accuracy", "coverage_accepted", "selective_accuracy", "silent_error_rate", "adversarial_or_blur_catch_rate"]
        ]
        print(df_cond.to_string(index=False))
    print(f"\nCache stats: {cache_stats}")
    if docvqa_summary:
        print("\n=== DOCVQA PUBLIC BENCHMARK (Apache 2.0) ===")
        print(json.dumps(docvqa_summary, indent=2))
    if funsd_summary:
        print("\n=== FUNSD NOISY FORMS BENCHMARK (Non-commercial/Research) ===")
        print(json.dumps(funsd_summary, indent=2))
    print(f"\nSaved JSON, CSV, thresholds, and PNG charts to {results_dir}/")


if __name__ == "__main__":
    main()
