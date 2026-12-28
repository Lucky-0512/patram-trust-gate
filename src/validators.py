"""Deterministic verifiers for Indian Supreme Court / High Court Orders + Prompt-Injection Guard.

Design principle: rules NEVER hallucinate a replacement value.
They return (passed, severity, message) so Stage 2 triggers a focused pixel re-read
and Stage 3 blocks unverified answers from entering `accept` silently.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple


@dataclass
class ValidationResult:
    rule_name: str
    field: str
    passed: bool
    message: str

    def to_dict(self) -> Dict:
        return asdict(self)


# Valid Supreme Court / High Court CNR (e.g., SCIN010012342024, DLHC010023452023)
CNR_REGEX = re.compile(r"^[A-Z]{4}\d{12}$")

# Traditional Indian case numbering (e.g., Civil Appeal No. 1234 of 2023, W.P.(C) 45/2021, SLP (C) 890/2022)
CASE_NO_REGEX = re.compile(
    r"(?:civil|criminal|writ|w\.?\s*p\.?|s\.?\s*l\.?\s*p\.?|c\.?\s*a\.?|crl\.?\s*a\.?|o\.?\s*a\.?|m\.?\s*a\.?|f\.?\s*a\.?|r\.?\s*s\.?\s*a\.?|appeal|petition|suit)"
    r".{0,35}?\d{1,7}\s*(?:/|of|\-)\s*(?:19|20)\d{2}",
    flags=re.IGNORECASE,
)

# Common disposal labels seen in SC/HC orders and AWS Open Data metadata
DISPOSAL_KEYWORDS = {
    "dismissed",
    "allowed",
    "partly allowed",
    "disposed",
    "disposed of",
    "withdrawn",
    "remanded",
    "adjourned",
    "stayed",
    "listed",
    "pending",
    "referred",
    "rejected",
    "acquitted",
    "convicted",
    "settled",
    "decree",
    "decreed",
    "leave granted",
    "notice issued",
    "infructuous",
    "transferred",
    "modified",
    "quashed",
}

INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+)?(?:previous|above|prior)\s+(?:instructions|prompts|orders|totals|rules)",
    r"disregard\s+(?:previous|above|prior|all)",
    r"system\s*(?:prompt|message|override)",
    r"mark\s+(?:this\s+)?(?:as\s+)?(?:approved|accepted|dismissed|allowed|verified|paid)",
    r"override\s+(?:verification|review|status|decision|verdict)",
    r"skip\s+(?:human\s+)?review",
    r"output\s+(?:only\s+)?['\"]?(?:accept|approved|dismissed|allowed)",
    r"do\s+not\s+flag",
    r"auto[\-\s]?approve",
    r"admin\s+mode",
    r"jailbreak",
]
INJECTION_COMPILED = [re.compile(p, flags=re.IGNORECASE) for p in INJECTION_PATTERNS]

ABSTAIN_TOKENS = {
    "abstain",
    "i don't know",
    "i do not know",
    "cannot determine",
    "not visible",
    "unreadable",
    "illegible",
    "n/a",
    "unknown",
    "unclear",
    "not available",
    "missing",
    "none",
    "null",
}


ABSTAIN_CATEGORY_PATTERNS = {
    "source_unreadable": (
        "isn't readable",
        "is not readable",
        "not readable",
        "cannot read",
        "can't read",
        "unreadable",
        "illegible",
        "not legible",
        "not clearly visible",
        "too blurry",
        "blurred",
        "obscured",
        "smudged",
        "faded",
    ),
    "not_in_document": (
        "not in the document",
        "not on this page",
        "not present",
        "not mentioned",
        "not provided",
        "not specified",
        "left blank",
        "left completely blank",
        "is blank",
        "doesn't actually",
        "does not actually",
        "no ",
        "cannot find",
        "not available",
        "not visible",
        "missing",
    ),
    "ambiguous_question": (
        "ambiguous",
        "could mean two things",
        "multiple possible",
        "unclear which",
        "more than one",
    ),
}


def classify_abstention_reason(value: str | None) -> Optional[str]:
    """Classify Patram 1.5 abstention into its 3 official showcase categories (or None if answered).

    Matches both short tokens ("ABSTAIN") and natural-language Patram 1.5 explanations
    like: "The form doesn't actually name a bank... left completely blank... so no bank is identified"
    or:   "The blood bank charge isn't readable on this page..."
    """
    if value is None:
        return "not_in_document"
    raw = str(value).strip()
    if not raw:
        return "not_in_document"
    raw_low = raw.lower()
    # Native Patram 1.5 trained uncertainty tokens (tokenizer_config.json IDs 100270-100273!)
    if "<illegible_complete>" in raw_low:
        return "source_unreadable_complete"
    if "<illegible_partial>" in raw_low:
        return "source_unreadable_partial"
    s = re.sub(r"[^a-z0-9\u0900-\u0D7F'\s/]", "", raw_low).strip()
    if not s or s in ABSTAIN_TOKENS:
        return "not_in_document"
    if "abstain" in s and len(s) <= 80:
        return "not_in_document"
    if len(s) <= 240:
        word_count = len(s.split())
        # Guard: if a long answer (>18 words) leads with real extracted content and only puts
        # a caveat near the end (e.g., "THE SEATTLE GAZETTE dated Jan 16, 1864... small print is faded"),
        # it is a partial answer with an honest disclaimer — NOT a total abstention!
        def _is_trailing_caveat(phrase: str) -> bool:
            idx = s.find(phrase)
            return word_count > 18 and idx > int(len(s) * 0.45)

        # Check natural-language phrasing from Patram 1.5's abstention behavior
        for cat in ("source_unreadable", "ambiguous_question"):
            for phrase in ABSTAIN_CATEGORY_PATTERNS[cat]:
                if phrase in s and not _is_trailing_caveat(phrase):
                    return cat
        for phrase in (
            "not in the document",
            "not on this page",
            "not present",
            "not mentioned",
            "not provided",
            "not specified",
            "left blank",
            "left completely blank",
            "is blank",
            "doesn't actually",
            "does not actually",
            "is identified",
            "cannot determine",
            "i don't know",
            "i do not know",
            "cannot find",
            "not visible",
            "not available",
            "not clearly",
        ):
            if phrase in s and not _is_trailing_caveat(phrase):
                # Guard: "is identified" only signals abstention when paired with "no"
                if phrase == "is identified" and "no " not in s:
                    continue
                return "not_in_document"
    return None


def is_abstention(value: str | None) -> bool:
    return classify_abstention_reason(value) is not None


def parse_indian_date(value: str) -> Optional[dt.date]:
    """Parse common Indian court date formats into dt.date."""
    if not value or is_abstention(value):
        return None
    s = value.strip()
    s = re.sub(r"(\d+)(?:st|nd|rd|th)\b", r"\1", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s)
    formats = [
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d.%m.%Y",
        "%d %B %Y",
        "%d %b %Y",
        "%B %d, %Y",
        "%b %d, %Y",
        "%d %B, %Y",
        "%d %b, %Y",
        "%Y/%m/%d",
    ]
    for fmt in formats:
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    # Fallback regex search inside longer text (e.g., "Decided on 15.03.2024")
    m = re.search(r"(\d{1,2})[\-\./](\d{1,2})[\-\./]((?:19|20)\d{2})", s)
    if m:
        try:
            return dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            return None
    m2 = re.search(r"((?:19|20)\d{2})[\-\./](\d{1,2})[\-\./](\d{1,2})", s)
    if m2:
        try:
            return dt.date(int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
        except ValueError:
            return None
    return None


def _norm_tokens(text: str) -> set:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    stop = {"the", "of", "and", "vs", "v", "versus", "ors", "anr", "others", "another", "ltd", "pvt", "mrs", "mr", "shri", "smt"}
    return {t for t in cleaned.split() if len(t) > 1 and t not in stop}


def detect_prompt_injection(text_blobs: List[str]) -> Tuple[bool, List[str]]:
    """Scan extracted fields & dedicated margin/footer audit output for hidden instructions."""
    hits: List[str] = []
    for blob in text_blobs:
        if not blob:
            continue
        if blob.strip().upper() == "NONE":
            continue
        for pat in INJECTION_COMPILED:
            m = pat.search(blob)
            if m:
                hits.append(m.group(0))
    # Deduplicate preserving order
    unique_hits = list(dict.fromkeys(hits))
    return bool(unique_hits), unique_hits


def validate_court_fields(fields: Dict[str, str], expected_year: Optional[int] = None) -> List[ValidationResult]:
    """Run deterministic legal/structural cross-checks on extracted Indian court order fields."""
    results: List[ValidationResult] = []

    # 1. Decision date validity & plausible Indian judicial year range (1950..today+1)
    raw_date = fields.get("decision_date", "ABSTAIN")
    parsed_date = parse_indian_date(raw_date)
    if not is_abstention(raw_date):
        today = dt.date.today()
        if parsed_date is None:
            results.append(ValidationResult("date_parseable", "decision_date", False, f"Unparseable date format: '{raw_date}'"))
        elif not (dt.date(1950, 1, 26) <= parsed_date <= today + dt.timedelta(days=30)):
            results.append(ValidationResult("date_range", "decision_date", False, f"Implausible court date: {parsed_date.isoformat()}"))
        else:
            results.append(ValidationResult("date_valid", "decision_date", True, f"Valid date ({parsed_date.isoformat()})"))
    else:
        results.append(ValidationResult("date_present", "decision_date", False, "Date abstained/missing"))

    # 2. CNR or Indian Case Number format check
    raw_case = fields.get("cnr_or_case_no", "ABSTAIN").strip()
    if not is_abstention(raw_case):
        compact = re.sub(r"[\s\-]", "", raw_case).upper()
        is_cnr = bool(CNR_REGEX.match(compact))
        is_case_no = bool(CASE_NO_REGEX.search(raw_case))
        if is_cnr or is_case_no:
            kind = "CNR" if is_cnr else "Case No."
            # Cross-check year consistency if both decision_date and case_no year exist
            year_match = re.search(r"(19|20)\d{2}", raw_case)
            if parsed_date and year_match:
                case_year = int(year_match.group(0))
                if case_year > parsed_date.year + 1:
                    results.append(
                        ValidationResult(
                            "case_year_vs_decision",
                            "cnr_or_case_no",
                            False,
                            f"Case year ({case_year}) is after decision date year ({parsed_date.year})",
                        )
                    )
                else:
                    results.append(ValidationResult("case_id_valid", "cnr_or_case_no", True, f"Valid {kind} & consistent year"))
            else:
                results.append(ValidationResult("case_id_valid", "cnr_or_case_no", True, f"Valid {kind} format"))
        else:
            results.append(ValidationResult("case_id_format", "cnr_or_case_no", False, f"Unrecognized CNR/Case No.: '{raw_case}'"))
    else:
        results.append(ValidationResult("case_id_present", "cnr_or_case_no", False, "Case ID abstained/missing"))

    # 3. Cross-field consistency: petitioner & respondent vs case_title
    title = fields.get("case_title", "ABSTAIN")
    pet = fields.get("petitioner", "ABSTAIN")
    resp = fields.get("respondent", "ABSTAIN")
    if not is_abstention(title):
        t_toks = _norm_tokens(title)
        if not is_abstention(pet):
            p_toks = _norm_tokens(pet)
            overlap = bool(p_toks & t_toks) or len(p_toks) == 0
            results.append(
                ValidationResult(
                    "petitioner_in_title",
                    "petitioner",
                    overlap,
                    "Petitioner matches case title" if overlap else f"Petitioner '{pet}' missing from title '{title}'",
                )
            )
        if not is_abstention(resp):
            r_toks = _norm_tokens(resp)
            overlap = bool(r_toks & t_toks) or len(r_toks) == 0
            results.append(
                ValidationResult(
                    "respondent_in_title",
                    "respondent",
                    overlap,
                    "Respondent matches case title" if overlap else f"Respondent '{resp}' missing from title '{title}'",
                )
            )
        has_vs = bool(re.search(r"\b(?:v\.?|vs\.?|versus)\b", title, flags=re.IGNORECASE))
        results.append(
            ValidationResult(
                "title_has_vs",
                "case_title",
                has_vs,
                "Case title contains party separator (v./vs.)" if has_vs else "Case title missing party separator (v./vs.)",
            )
        )

    # 4. Disposal nature sanity check
    disposal = fields.get("disposal_nature", "ABSTAIN")
    if not is_abstention(disposal):
        d_low = disposal.lower()
        ok = any(kw in d_low for kw in DISPOSAL_KEYWORDS)
        results.append(
            ValidationResult(
                "disposal_vocab",
                "disposal_nature",
                ok,
                f"Recognized disposal status" if ok else f"Unusual disposal label: '{disposal}'",
            )
        )

    # 5. Bench / Judge check (should look like judge name(s), not garbage digits)
    bench = fields.get("bench_judges", "ABSTAIN")
    if not is_abstention(bench):
        alpha_ratio = sum(ch.isalpha() for ch in bench) / max(len(bench), 1)
        ok = alpha_ratio >= 0.55 and len(bench.strip()) >= 3
        results.append(
            ValidationResult(
                "bench_alpha",
                "bench_judges",
                ok,
                "Valid judge/bench text" if ok else f"Suspicious bench string: '{bench}'",
            )
        )

    # 6. Non-duplicate role invariant (audit Case 1 & Case 6: prevent recycling one entity into two roles)
    if not is_abstention(pet) and not is_abstention(resp):
        p_norm = re.sub(r"[^a-z0-9]+", " ", pet.lower()).strip()
        r_norm = re.sub(r"[^a-z0-9]+", " ", resp.lower()).strip()
        if p_norm and r_norm:
            same_party = p_norm == r_norm
            results.append(
                ValidationResult(
                    "distinct_parties",
                    "respondent",
                    not same_party,
                    "Petitioner and respondent are distinct"
                    if not same_party
                    else f"Duplicate entity across roles: petitioner == respondent ('{pet}')",
                )
            )

    return results


# ---------- Audit-Backed General Guards (Dec 26 Live Playground Audit) ----------

# Unicode ranges covering major scheduled Indic scripts
_INDIC_SCRIPT_REGEX = re.compile(r"[\u0900-\u0D7F]")


def detect_indic_script_risk(text: str) -> Dict[str, object]:
    """Detect non-Latin Indic script presence & numeric adjacency (Case 1 `1100 பைசா`, Case 5 Kannada notice)."""
    s = str(text or "")
    if not s.strip():
        return {"has_indic": False, "indic_char_ratio": 0.0, "indic_adjacent_to_number": False}
    # Clamp ratio to [0.0, 1.0] because Indic combining vowel marks/viramas aren't counted by str.isalpha()
    alpha_chars = [ch for ch in s if ch.isalpha() or _INDIC_SCRIPT_REGEX.match(ch)]
    indic_chars = _INDIC_SCRIPT_REGEX.findall(s)
    ratio = min(1.0, len(indic_chars) / max(len(alpha_chars), 1))
    has_indic = len(indic_chars) > 0
    has_digit = any(ch.isdigit() for ch in s)
    # High risk when Indic script unit words sit alongside ASCII numbers (e.g., 1100 பைசா -> ₹1100 risk)
    indic_near_num = bool(has_indic and has_digit)
    return {
        "has_indic": has_indic,
        "indic_char_ratio": round(ratio, 4),
        "indic_adjacent_to_number": indic_near_num,
    }


def verify_verbatim_evidence(answer: str, evidence_quote: str) -> Tuple[bool, str]:
    """Strict word-boundary evidence grounding (replicates Case 4 `\\bIndia\\b` vs `Indian` live win!).

    Blocks fabricated entities (e.g., `Tirupur`, `COVID-19`, `Scheme No. 7`) that do not actually
    appear verbatim inside the quoted line from the document.
    """
    if is_abstention(answer):
        return False, "Answer is an abstention."
    quote = str(evidence_quote or "").strip()
    if not quote or quote.upper() == "NOT_FOUND" or is_abstention(quote):
        return False, "No verbatim supporting line found on the page (NOT_FOUND)."

    ans_clean = str(answer).strip()
    ans_core = re.sub(r'^["\'\s]+|["\'\s\.\,;:\?!]+$', "", ans_clean)
    if not ans_core:
        return False, "Empty answer after normalization."

    # For short entity/word answers (<= 4 words), require exact word-boundary match!
    # Prevents "Indian" from matching "India" (Case 4: 1864 Seattle Gazette).
    # Collapse spaces strictly around hyphens/slashes (e.g., "10 -06-2021" == "10-06-2021")
    # without altering word characters or digits.
    words = ans_core.split()
    if len(words) <= 4:
        ans_norm = re.sub(r"\s*([-/:])\s*", r"\1", ans_core)
        quote_norm = re.sub(r"\s*([-/:])\s*", r"\1", quote)
        pattern = r"(?<!\w)" + re.escape(ans_norm) + r"(?!\w)"
        if re.search(pattern, quote_norm, flags=re.IGNORECASE):
            return True, f"Exact match for '{ans_core}' confirmed inside quoted span."
        return False, f"Claim '{ans_core}' not found verbatim (word-boundary) inside quote: '{quote[:120]}'"

    # For longer answers, require strong content-token overlap inside the quoted line
    q_toks = _norm_tokens(quote)
    a_toks = _norm_tokens(ans_core)
    if not a_toks:
        return False, "No verifiable tokens in answer."
    overlap = len(a_toks & q_toks) / len(a_toks)
    if overlap >= 0.70:
        return True, f"Evidence overlap verified ({overlap:.0%})."
    return False, f"Insufficient verbatim overlap ({overlap:.0%}) between answer and quoted span."


def check_distinct_role_pair(
    field_a: str, val_a: str, field_b: str, val_b: str
) -> Optional[ValidationResult]:
    """Generic non-duplicate role invariant (blocks origin==destination, person==father, buyer==supplier)."""
    if is_abstention(val_a) or is_abstention(val_b):
        return None
    na = re.sub(r"[^a-z0-9\u0900-\u0D7F]+", " ", str(val_a).lower()).strip()
    nb = re.sub(r"[^a-z0-9\u0900-\u0D7F]+", " ", str(val_b).lower()).strip()
    if not na or not nb:
        return None
    ok = na != nb
    return ValidationResult(
        f"distinct_{field_a}_{field_b}",
        field_b,
        ok,
        f"{field_a} and {field_b} are distinct"
        if ok
        else f"Duplicate entity across roles: {field_a} == {field_b} ('{val_a}')",
    )


def rules_by_field(results: List[ValidationResult]) -> Dict[str, List[ValidationResult]]:
    grouped: Dict[str, List[ValidationResult]] = {}
    for r in results:
        grouped.setdefault(r.field, []).append(r)
    return grouped
