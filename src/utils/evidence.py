"""
Evidence Extraction & Weighting  (Phase 3)
==========================================
Transforms the flat list of supporting_evidence strings produced by the LLM
into a structured, ranked list of EvidenceItem objects — each with a field
name, value, importance weight, and explanation.

The weight represents how strongly this piece of evidence drives the
recoverability verdict (0 = irrelevant, 1 = decisive).

Two modes:
  1. parse_llm_evidence()  – upgrades evidence already produced by the LLM.
  2. extract_rule_evidence() – deterministic extraction from claim fields
     (used when LLM is unavailable, or to supplement LLM evidence).

Output format per item:
{
    "field":  "ec_PriorAuthorization",
    "value":  "AUTH-998877",
    "weight": 0.92,
    "reason": "Authorization exists despite CARC 197 — payer error"
}
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.models import JoinedClaim
from src.utils.claim_parser import (
    compute_timely_filing_days,
    get_filing_limit,
    is_truly_late_filing,
)
from src.domain_knowledge import CARC_CODES, DELAY_REASON_CODES, CLAIM_FREQUENCY_CODES

logger = logging.getLogger(__name__)


@dataclass
class EvidenceItem:
    field:  str
    value:  Any
    weight: float   # 0.0 – 1.0
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field":  self.field,
            "value":  self.value,
            "weight": round(self.weight, 3),
            "reason": self.reason,
        }


# ── Weight catalogue — how decisive each type of evidence is ─────────────────
# These are informed by RCM domain knowledge.
EVIDENCE_WEIGHTS: Dict[str, float] = {
    # Prior auth
    "ec_PriorAuthorization_present_but_197": 0.95,
    "ec_PriorAuthorization_absent_197":      0.25,
    # Timely filing
    "timely_filing_not_late":                0.90,
    "timely_filing_delay_code_present":      0.65,
    "timely_filing_genuinely_late":          0.10,
    "timely_filing_data_missing":            0.40,
    # Claim frequency
    "frequency_replacement_denied_dup":      0.88,
    "frequency_original_denied_dup":         0.45,
    # Missing info
    "rarc_missing_modifier":                 0.85,
    "rarc_missing_documentation":            0.75,
    # Medical necessity
    "auth_present_for_med_nec":              0.60,
    "no_auth_for_auth_required_proc":        0.35,
    # Diagnosis / procedure
    "diagnosis_supports_procedure":          0.55,
    "diagnosis_procedure_mismatch":          0.30,
    # Amount / payer
    "high_value_claim":                      0.50,
    "payer_known_denial_pattern":            0.55,
    # Generic fallback
    "generic_claim_field":                   0.40,
}


# ── Deterministic extraction from claim fields ────────────────────────────────

def extract_rule_evidence(claim: JoinedClaim) -> List[EvidenceItem]:
    """
    Deterministically extract weighted evidence items from a JoinedClaim.

    This runs without the LLM and is always available as a baseline.
    """
    items: List[EvidenceItem] = []
    carc_codes = claim.claim_835.carc_codes
    primary_carc = carc_codes[0] if carc_codes else ""

    # ── Prior auth evidence ─────────────────────────────────────────────────
    auth_837 = claim.claim_837.ec_PriorAuthorization
    auth_835 = claim.claim_835.pc_PriorAuthNum

    if primary_carc == "197":
        if auth_837:
            items.append(EvidenceItem(
                field  = "ec_PriorAuthorization",
                value  = auth_837,
                weight = EVIDENCE_WEIGHTS["ec_PriorAuthorization_present_but_197"],
                reason = (
                    f"Authorization '{auth_837}' was submitted on the 837 yet the payer "
                    f"issued CARC 197 (no auth). This is a payer-side system error — "
                    f"the claim is highly recoverable via appeal."
                ),
            ))
        else:
            items.append(EvidenceItem(
                field  = "ec_PriorAuthorization",
                value  = None,
                weight = EVIDENCE_WEIGHTS["ec_PriorAuthorization_absent_197"],
                reason = (
                    "No prior authorization found in the 837 submission for a procedure "
                    "that requires auth. Retro-authorization may be possible but is not guaranteed."
                ),
            ))

    if auth_835 and primary_carc != "197":
        items.append(EvidenceItem(
            field  = "pc_PriorAuthNum",
            value  = auth_835,
            weight = 0.60,
            reason = "Prior auth number recorded on the remittance; payer had auth info.",
        ))

    # ── Timely filing evidence ──────────────────────────────────────────────
    if primary_carc == "29":
        days       = compute_timely_filing_days(claim)
        limit      = get_filing_limit(claim)
        truly_late = is_truly_late_filing(claim)
        delay_code = claim.claim_837.ec_DelayReasonCode

        if days is not None:
            items.append(EvidenceItem(
                field  = "days_to_submit",
                value  = days,
                weight = EVIDENCE_WEIGHTS["timely_filing_not_late"] if truly_late is False
                         else EVIDENCE_WEIGHTS["timely_filing_genuinely_late"],
                reason = (
                    f"Claim filed {days} days after service. "
                    f"Applicable limit for {claim.insurance_type}: {limit} days. "
                    + ("NOT late by payer rules — potential payer error."
                       if truly_late is False else
                       "Filing deadline exceeded.")
                ),
            ))

        if delay_code:
            desc = DELAY_REASON_CODES.get(delay_code, f"code {delay_code}")
            items.append(EvidenceItem(
                field  = "ec_DelayReasonCode",
                value  = delay_code,
                weight = EVIDENCE_WEIGHTS["timely_filing_delay_code_present"],
                reason = (
                    f"Delay reason code {delay_code} ({desc}) is present, which may "
                    f"qualify for a timely filing exception under payer policy."
                ),
            ))

    # ── Claim frequency evidence ────────────────────────────────────────────
    freq = claim.claim_837.ec_ClaimFrequency
    if primary_carc in ("18", "97") and freq:
        freq_desc = CLAIM_FREQUENCY_CODES.get(freq, f"code {freq}")
        if freq == "7":
            items.append(EvidenceItem(
                field  = "ec_ClaimFrequency",
                value  = freq,
                weight = EVIDENCE_WEIGHTS["frequency_replacement_denied_dup"],
                reason = (
                    f"Claim frequency = 7 ({freq_desc}). A replacement claim corrects a "
                    f"prior submission and should not be treated as a duplicate (CARC "
                    f"{primary_carc}). This denial is highly likely to be a payer error."
                ),
            ))
        else:
            items.append(EvidenceItem(
                field  = "ec_ClaimFrequency",
                value  = freq,
                weight = EVIDENCE_WEIGHTS["frequency_original_denied_dup"],
                reason = (
                    f"Claim frequency = {freq} ({freq_desc}). May have been submitted "
                    f"previously — investigate whether a prior claim was adjudicated for "
                    f"this service date and provider."
                ),
            ))

    # ── RARC remark code evidence ───────────────────────────────────────────
    for sl in claim.claim_835.service_lines:
        rarc = (sl.pcl_RemarkCodes or "").strip()
        if not rarc:
            continue
        if rarc in ("N20", "M20"):
            items.append(EvidenceItem(
                field  = "pcl_RemarkCodes",
                value  = rarc,
                weight = EVIDENCE_WEIGHTS["rarc_missing_modifier"],
                reason = (
                    f"RARC {rarc}: Missing or invalid HCPCS modifier. "
                    f"Adding the correct laterality (LT/RT) or other required modifier "
                    f"and resubmitting is typically successful."
                ),
            ))
        elif rarc in ("N386", "N115"):
            items.append(EvidenceItem(
                field  = "pcl_RemarkCodes",
                value  = rarc,
                weight = EVIDENCE_WEIGHTS["rarc_missing_documentation"],
                reason = (
                    f"RARC {rarc}: Payer applied clinical guidelines. Medical necessity "
                    f"documentation or peer-to-peer review is required to challenge this."
                ),
            ))

    # ── Claim amount (high-value claims warrant extra scrutiny) ─────────────
    amount = claim.claim_835.pc_ClaimAmount
    if amount >= 10_000:
        items.append(EvidenceItem(
            field  = "pc_ClaimAmount",
            value  = amount,
            weight = EVIDENCE_WEIGHTS["high_value_claim"],
            reason = (
                f"High-value claim (${amount:,.2f}) — appeal effort is economically "
                f"justified even at moderate recovery probability."
            ),
        ))

    # ── Always include CARC context ─────────────────────────────────────────
    carc_info = CARC_CODES.get(primary_carc, ("Unknown", "Unknown CARC", "low"))
    items.append(EvidenceItem(
        field  = "pcla_AdjustmentReason",
        value  = primary_carc,
        weight = 0.70,
        reason = (
            f"CARC {primary_carc} ({carc_info[0]}): {carc_info[1]}. "
            f"Typical recoverability: {carc_info[2]}."
        ),
    ))

    # Sort by weight descending
    items.sort(key=lambda e: e.weight, reverse=True)
    return items


# ── LLM evidence upgrader ─────────────────────────────────────────────────────

def parse_llm_evidence(
    raw_evidence: List[Any],
    claim: JoinedClaim,
) -> List[EvidenceItem]:
    """
    Upgrade the LLM's raw supporting_evidence list into weighted EvidenceItems.

    The LLM may return either:
    - List[str]  – old format: "field = value (reason)"
    - List[dict] – already structured

    If the LLM already returned weighted dicts, validate and return them.
    If the LLM returned strings, parse and assign weights heuristically.
    Then merge with rule-extracted evidence to fill any gaps.
    """
    if not raw_evidence:
        return extract_rule_evidence(claim)

    parsed: List[EvidenceItem] = []

    # ── Handle already-structured dict evidence ──────────────────────────────
    if raw_evidence and isinstance(raw_evidence[0], dict):
        for item in raw_evidence:
            try:
                parsed.append(EvidenceItem(
                    field  = str(item.get("field",  "unknown_field")),
                    value  = item.get("value",  ""),
                    weight = float(item.get("weight", 0.50)),
                    reason = str(item.get("reason", "")),
                ))
            except (TypeError, ValueError) as exc:
                logger.debug("Skipping malformed evidence item: %s – %s", item, exc)
        if parsed:
            parsed.sort(key=lambda e: e.weight, reverse=True)
            return parsed

    # ── Handle string evidence — parse heuristically ─────────────────────────
    for raw_str in raw_evidence:
        if not isinstance(raw_str, str):
            continue
        # Try to extract field name (often the first word or before "=")
        field_match = re.match(r"^([\w_]+)\s*[=:]\s*(.+)$", raw_str.strip())
        if field_match:
            field_name = field_match.group(1).strip()
            rest       = field_match.group(2).strip()
        else:
            field_name = "evidence_note"
            rest       = raw_str.strip()

        weight = _heuristic_weight(field_name, rest, claim)
        parsed.append(EvidenceItem(
            field  = field_name,
            value  = rest[:120],    # truncate long values
            weight = weight,
            reason = rest,
        ))

    # Supplement with any rule evidence not already covered
    rule_items = extract_rule_evidence(claim)
    existing_fields = {e.field for e in parsed}
    for ri in rule_items:
        if ri.field not in existing_fields:
            parsed.append(ri)

    parsed.sort(key=lambda e: e.weight, reverse=True)
    return parsed[:10]   # cap at 10 items to keep output clean


def _heuristic_weight(field: str, value: str, claim: JoinedClaim) -> float:
    """
    Assign a weight based on field name and value content.
    Used when the LLM returns unweighted string evidence.
    """
    carc = claim.claim_835.carc_codes[0] if claim.claim_835.carc_codes else ""

    # High-weight patterns
    if "priorauthor" in field.lower() or "auth" in field.lower():
        return 0.90 if carc == "197" else 0.60
    if "delay" in field.lower() and carc == "29":
        return 0.65
    if "frequency" in field.lower() and carc in ("18", "97"):
        return 0.85
    if "remark" in field.lower() or "rarc" in field.lower():
        return 0.75
    if "days" in field.lower() or "timely" in field.lower():
        return 0.70
    if "amount" in field.lower() or "paid" in field.lower():
        return 0.50
    if "diagnosis" in field.lower():
        return 0.55
    if "procedure" in field.lower():
        return 0.55

    return 0.45   # generic fallback
