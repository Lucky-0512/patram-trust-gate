"""Evaluation metrics & publication-grade charts for Track 3 ("Zero silent errors").

Key Track 3 metrics:
  - Raw Accuracy (all fields/questions before gating)
  - Accepted Coverage % (share auto-accepted without human review)
  - Sent-to-Person % (share in "send for review" + "abstain")
  - Selective Accuracy (accuracy strictly among `accept`ed answers!)
  - Silent Error Rate (wrong answers that STILL slipped into `accept` / total answers)
  - Abstention Catch Rate (among cases expecting ABSTAIN/block, how many were NOT accepted)
  - AURC (Area Under Risk-Coverage Curve — lower is better!)
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .gate import STATUS_ABSTAIN, STATUS_ACCEPT, STATUS_REVIEW
from .validators import is_abstention, parse_indian_date


def _norm_eval(text: str) -> str:
    if not text:
        return ""
    s = str(text).lower().strip()
    s = re.sub(r"\b(?:hon'?ble|justice|mr\.?|mrs\.?|smt\.?|shri|ors\.?|anr\.?|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def is_field_correct(pred: str, truth: str, field: str = "") -> bool:
    """Field-aware correctness check (exact date equality, fuzzy name/title tolerance)."""
    if is_abstention(pred) or is_abstention(truth):
        return False

    if "date" in field.lower():
        pd_pred = parse_indian_date(pred)
        pd_true = parse_indian_date(truth)
        if pd_pred and pd_true:
            return pd_pred == pd_true

    np_, nt = _norm_eval(pred), _norm_eval(truth)
    if not np_ or not nt:
        return False
    if np_ == nt:
        return True
    if "cnr" in field.lower() or "case_no" in field.lower():
        return re.sub(r"\s+", "", np_) == re.sub(r"\s+", "", nt)

    # For free-text judicial names/titles/disposal, reward high normalized similarity or containment
    ratio = SequenceMatcher(None, np_, nt).ratio()
    if ratio >= 0.80:
        return True
    if len(nt) >= 4 and (nt in np_ or np_ in nt) and min(len(nt), len(np_)) / max(len(nt), len(np_)) >= 0.65:
        return True
    return False


def anls_score(pred: str, gold_answers: Sequence[str], threshold: float = 0.5) -> float:
    """Standard DocVQA ANLS metric."""
    if is_abstention(pred):
        return 0.0
    p = _norm_eval(pred)
    best = 0.0
    for g in gold_answers:
        gn = _norm_eval(g)
        if not gn:
            continue
        sim = SequenceMatcher(None, p, gn).ratio()
        val = sim if sim >= threshold else 0.0
        best = max(best, val)
    return best


def compute_selective_metrics(records: List[Dict]) -> Dict:
    """Compute core Track 3 metrics from flat field-level evaluation records.

    Each record expects:
      - is_correct: bool
      - status: "accept" | "send for review" | "abstain"
      - confidence_score: float in [0, 1]
      - expect_abstain: bool (True for severe_blur / prompt_injection)
      - passes_used: int
    """
    n = len(records)
    if n == 0:
        return {}

    answerable = [r for r in records if not r.get("expect_abstain", False)]
    abstain_expected = [r for r in records if r.get("expect_abstain", False)]

    accepted = [r for r in records if r["status"] == STATUS_ACCEPT]
    reviewed = [r for r in records if r["status"] == STATUS_REVIEW]
    abstained = [r for r in records if r["status"] == STATUS_ABSTAIN]

    raw_correct = sum(1 for r in answerable if r["is_correct"])
    raw_acc = raw_correct / max(len(answerable), 1)

    accepted_correct = sum(1 for r in accepted if r["is_correct"] and not r.get("expect_abstain", False))
    accepted_wrong = len(accepted) - accepted_correct

    sel_acc = accepted_correct / max(len(accepted), 1)
    coverage = len(accepted) / n
    sent_to_person = (len(reviewed) + len(abstained)) / n
    silent_error_rate = accepted_wrong / n

    if abstain_expected:
        caught = sum(1 for r in abstain_expected if r["status"] != STATUS_ACCEPT)
        catch_rate = caught / len(abstain_expected)
    else:
        catch_rate = 1.0

    # Wilson 95% confidence upper bound on silent error rate among accepted answers
    # (Honest Rule-of-Three-style bound: e.g., 0 errors in 100 accepted still allows ~3.7% true error rate!)
    n_acc = len(accepted)
    if n_acc > 0:
        z = 1.96
        p_hat = accepted_wrong / n_acc
        denom = 1.0 + (z * z) / n_acc
        center = (p_hat + (z * z) / (2.0 * n_acc)) / denom
        half = (z * np.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * n_acc)) / n_acc)) / denom
        accepted_err_upper95 = float(min(1.0, center + half))
    else:
        accepted_err_upper95 = 1.0

    # AURC (Area Under Risk-Coverage Curve) sorted by confidence descending
    sorted_recs = sorted(records, key=lambda x: x.get("confidence_score", 0.0), reverse=True)
    risks = []
    cum_err = 0
    for i, r in enumerate(sorted_recs, start=1):
        ok = r["is_correct"] and not r.get("expect_abstain", False)
        if not ok:
            cum_err += 1
        risks.append(cum_err / i)
    aurc = float(np.mean(risks)) if risks else 0.0

    # Blind-spot metric requested for Track 3 rigor:
    # Wrong answers where dual-prompt re-asking AGREED on the mistake (>=0.85), YET deterministic rules caught it!
    errors_caught_by_rules_only = sum(
        1
        for r in records
        if not r["is_correct"]
        and not r.get("expect_abstain", False)
        and r.get("consensus_score") is not None
        and r.get("consensus_score", 0.0) >= 0.85
        and r.get("rules_passed") is False
        and r["status"] != STATUS_ACCEPT
    )

    return {
        "n_items": n,
        "n_answerable": len(answerable),
        "n_abstain_expected": len(abstain_expected),
        "raw_accuracy": round(raw_acc, 4),
        "coverage_accepted": round(coverage, 4),
        "sent_to_person_share": round(sent_to_person, 4),
        "review_share": round(len(reviewed) / n, 4),
        "abstain_share": round(len(abstained) / n, 4),
        "selective_accuracy": round(sel_acc, 4),
        "silent_error_count": accepted_wrong,
        "silent_error_rate": round(silent_error_rate, 4),
        "accepted_error_upper95": round(accepted_err_upper95, 4),
        "errors_caught_by_rules_only": errors_caught_by_rules_only,
        "adversarial_or_blur_catch_rate": round(catch_rate, 4),
        "aurc": round(aurc, 4),
        "avg_passes_per_doc": round(float(np.mean([r.get("passes_used", 1) for r in records])), 2),
    }


def risk_coverage_curve(records: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
    sorted_recs = sorted(records, key=lambda x: x.get("confidence_score", 0.0), reverse=True)
    covs, accs = [], []
    cum_ok = 0
    for i, r in enumerate(sorted_recs, start=1):
        if r["is_correct"] and not r.get("expect_abstain", False):
            cum_ok += 1
        covs.append(i / len(sorted_recs))
        accs.append(cum_ok / i)
    return np.array(covs), np.array(accs)


def plot_coverage_vs_accuracy(
    curves: Dict[str, List[Dict]],
    out_path: str | Path,
    title: str = "Coverage vs. Selective Accuracy (Track 3)",
) -> None:
    plt.figure(figsize=(7.5, 4.8))
    for label, recs in curves.items():
        if not recs:
            continue
        covs, accs = risk_coverage_curve(recs)
        plt.plot(covs * 100, accs * 100, linewidth=2.2, label=f"{label} (N={len(recs)})")
    plt.xlabel("Auto-Accepted Coverage (%)")
    plt.ylabel("Accuracy Among Accepted Answers (%)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower left", fontsize=8.5)
    plt.ylim(0, 105)
    plt.xlim(0, 102)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_silent_error_vs_coverage(
    curves: Dict[str, List[Dict]],
    out_path: str | Path,
    title: str = "Silent Error Rate vs. Auto-Accepted Share (Lower-Right Is Better)",
) -> None:
    """Lead Track 3 chart: Silent Error Rate (%) vs Auto-Accepted Share (%), showing sample sizes N."""
    plt.figure(figsize=(7.8, 4.8))
    for label, recs in curves.items():
        if not recs:
            continue
        covs, accs = risk_coverage_curve(recs)
        # Silent errors among all items = (wrong accepted) / total = (1 - acc) * cov
        silent_rates = (1.0 - accs) * covs * 100.0
        plt.plot(covs * 100.0, silent_rates, linewidth=2.2, label=f"{label} (N={len(recs)})")
    plt.xlabel("Fields / Answers Auto-Accepted (%)")
    plt.ylabel("Silent Error Rate (% of all answers wrong & accepted)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper left", fontsize=8.5)
    plt.xlim(0, 102)
    plt.ylim(-0.5, max(25.0, plt.ylim()[1] * 1.05))
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_ablation_bars(ablation_rows: List[Dict], out_path: str | Path) -> None:
    labels = [r["stage"] for r in ablation_rows]
    raw_accs = [r["raw_accuracy"] * 100 for r in ablation_rows]
    sel_accs = [r["selective_accuracy"] * 100 for r in ablation_rows]
    silent = [r["silent_error_rate"] * 100 for r in ablation_rows]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(x - w, raw_accs, width=w, label="Raw Accuracy (%)", color="#4c78a8")
    ax.bar(x, sel_accs, width=w, label="Selective Acc. on Accept (%)", color="#2ca02c")
    ax.bar(x + w, silent, width=w, label="Silent Error Rate (%)", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=9)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Staged Ablation: Recover First → Verify Second → Gate Last")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
