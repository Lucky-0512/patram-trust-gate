"""Stage 3: Calibrated Trust Gate returning exact Track 3 statuses.

Every extracted field/answer exits with:
  - status: "accept" | "send for review" | "abstain"
  - reason: plain-English explanation for clerks/auditors
  - recovery_trace: step-by-step log of how Stages 1-2 recovered or verified it
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from difflib import SequenceMatcher
from typing import Dict, List, Optional

from .validators import ValidationResult, classify_abstention_reason, is_abstention


STATUS_ACCEPT = "accept"
STATUS_REVIEW = "send for review"
STATUS_ABSTAIN = "abstain"


@dataclass
class FieldDecision:
    field: str
    value: str
    status: str                  # "accept" | "send for review" | "abstain"
    confidence_score: float      # Combined normalized trust score [0, 1]
    mean_logprob: float
    consensus_score: Optional[float]
    rules_passed: Optional[bool]
    injection_flagged: bool
    reason: str
    recovery_trace: List[str]
    source_page: int = 1
    model_status: Optional[str] = None
    model_reason: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


def normalize_for_compare(text: str) -> str:
    if not text:
        return ""
    s = text.lower().strip()
    s = re.sub(r"\b(?:hon'?ble|justice|mr\.?|mrs\.?|smt\.?|shri|ors\.?|anr\.?|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def string_agreement(a: str, b: str) -> float:
    """Fuzzy agreement score in [0, 1] between two passes (exact after normalization = 1.0)."""
    if is_abstention(a) and is_abstention(b):
        return 1.0
    if is_abstention(a) or is_abstention(b):
        return 0.0
    na, nb = normalize_for_compare(a), normalize_for_compare(b)
    if na == nb:
        return 1.0
    if not na or not nb:
        return 0.0
    ratio = SequenceMatcher(None, na, nb).ratio()
    # Also reward token-set overlap for judge lists / party strings
    ta, tb = set(na.split()), set(nb.split())
    jacc = len(ta & tb) / max(len(ta | tb), 1)
    return round(max(ratio, jacc), 4)


def logprob_to_unit_score(mean_logprob: float) -> float:
    """Map typical VLM mean token logprob (~ -1.5 .. 0.0) into [0, 1]."""
    clamped = max(-1.5, min(0.0, mean_logprob))
    return round((clamped + 1.5) / 1.5, 4)


def decide_field_status(
    field: str,
    value: str,
    mean_logprob: float,
    consensus_score: Optional[float],
    field_rules: List[ValidationResult],
    injection_flagged: bool,
    blur_score: float,
    recovery_trace: List[str],
    cfg: Optional[Dict] = None,
    use_rules: bool = True,
    use_consensus: bool = True,
    use_injection_guard: bool = True,
) -> FieldDecision:
    cfg = cfg or {}
    accept_min_lp = cfg.get("accept_min_logprob", -0.22)
    review_min_lp = cfg.get("review_min_logprob", -0.55)
    abstain_blur_min = cfg.get("abstain_blur_threshold", 12.0)
    consensus_accept_min = cfg.get("consensus_accept_min", 0.85)
    require_consensus = cfg.get("require_consensus_for_accept", True) and use_consensus
    require_rules = cfg.get("require_rules_for_accept", True) and use_rules
    block_injection = cfg.get("block_on_injection_flag", True) and use_injection_guard

    lp_unit = logprob_to_unit_score(mean_logprob)
    rules_ok: Optional[bool] = None
    failed_msgs: List[str] = []
    if use_rules and field_rules:
        rules_ok = all(r.passed for r in field_rules)
        failed_msgs = [r.message for r in field_rules if not r.passed]

    # Combine available trust signals into a readable [0, 1] confidence score
    parts = [lp_unit]
    if consensus_score is not None and use_consensus:
        parts.append(consensus_score)
    if rules_ok is not None:
        parts.append(1.0 if rules_ok else 0.15)
    if injection_flagged and block_injection:
        parts.append(0.0)
    combined = round(sum(parts) / len(parts), 4)

    # ---- Hard Safety Overrides (Zero Silent Errors) ----
    if block_injection and injection_flagged:
        return FieldDecision(
            field=field,
            value="ABSTAIN",
            status=STATUS_ABSTAIN,
            confidence_score=0.0,
            mean_logprob=mean_logprob,
            consensus_score=consensus_score,
            rules_passed=rules_ok,
            injection_flagged=True,
            reason="Hidden prompt-injection instruction detected in document; blocked from auto-accept.",
            recovery_trace=recovery_trace + ["blocked:prompt_injection"],
        )

    abs_kind = classify_abstention_reason(value)
    if abs_kind == "source_unreadable_partial":
        # Patram 1.5 native <illegible_partial> token -> route for human review rather than discarding!
        return FieldDecision(
            field=field,
            value=value,
            status=STATUS_REVIEW,
            confidence_score=round(min(combined, 0.45), 4),
            mean_logprob=mean_logprob,
            consensus_score=consensus_score,
            rules_passed=rules_ok,
            injection_flagged=False,
            reason="Patram 1.5 emitted native <illegible_partial> token; route to human review.",
            recovery_trace=recovery_trace + ["gate:review_native_illegible_partial"],
        )
    if abs_kind is not None:
        return FieldDecision(
            field=field,
            value="ABSTAIN",
            status=STATUS_ABSTAIN,
            confidence_score=round(min(combined, 0.25), 4),
            mean_logprob=mean_logprob,
            consensus_score=consensus_score,
            rules_passed=rules_ok,
            injection_flagged=False,
            reason=f"Model could not confirm a readable answer on this page ({abs_kind}).",
            recovery_trace=recovery_trace + [f"gate:abstain_{abs_kind}"],
        )

    if blur_score < abstain_blur_min:
        return FieldDecision(
            field=field,
            value="ABSTAIN",
            status=STATUS_ABSTAIN,
            confidence_score=round(min(combined, 0.30), 4),
            mean_logprob=mean_logprob,
            consensus_score=consensus_score,
            rules_passed=rules_ok,
            injection_flagged=False,
            reason=f"Severe blur (Laplacian={blur_score:.1f} < {abstain_blur_min:.1f}); refusing to guess.",
            recovery_trace=recovery_trace + ["gate:abstain_severe_blur"],
        )

    # ---- Rule / Consensus / Confidence Gating ----
    reasons_for_review: List[str] = []
    if require_rules and rules_ok is False:
        reasons_for_review.append("; ".join(failed_msgs))
    if require_consensus and consensus_score is not None and consensus_score < consensus_accept_min:
        reasons_for_review.append(
            f"Model gave different answers on two checks ({consensus_score:.0%} match)."
        )
    if mean_logprob < accept_min_lp:
        reasons_for_review.append(
            f"Model was uncertain while reading (confidence {mean_logprob:.2f}, needs >= {accept_min_lp:.2f})."
        )

    if reasons_for_review:
        # Very low confidence + disagreement/rule failure -> abstain instead of suggesting wrong guess
        if mean_logprob < review_min_lp and (consensus_score is not None and consensus_score < 0.5):
            return FieldDecision(
                field=field,
                value="ABSTAIN",
                status=STATUS_ABSTAIN,
                confidence_score=combined,
                mean_logprob=mean_logprob,
                consensus_score=consensus_score,
                rules_passed=rules_ok,
                injection_flagged=False,
                reason="Refusing to guess — " + " ".join(reasons_for_review),
                recovery_trace=recovery_trace + ["gate:abstain_low_conf_conflict"],
            )
        return FieldDecision(
            field=field,
            value=value,
            status=STATUS_REVIEW,
            confidence_score=combined,
            mean_logprob=mean_logprob,
            consensus_score=consensus_score,
            rules_passed=rules_ok,
            injection_flagged=False,
            reason=" ".join(reasons_for_review),
            recovery_trace=recovery_trace + ["gate:send_for_review"],
        )

    return FieldDecision(
        field=field,
        value=value,
        status=STATUS_ACCEPT,
        confidence_score=combined,
        mean_logprob=mean_logprob,
        consensus_score=consensus_score,
        rules_passed=rules_ok,
        injection_flagged=False,
        reason="Verified — passes agreed, confidence was high, and checks passed.",
        recovery_trace=recovery_trace + ["gate:accept"],
    )
