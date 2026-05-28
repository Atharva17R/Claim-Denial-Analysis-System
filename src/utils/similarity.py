"""
Similarity engine for Problem 2 – Historical Pattern Matching.

Defines a multi-dimensional similarity score between claims using
field-level weights reflecting domain importance.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.models import JoinedClaim

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Similarity weights (must sum to 1.0)
# Rationale: payer + procedure are the strongest
# predictors of denial patterns; diagnosis and
# insurance type add contextual signal.
# ─────────────────────────────────────────────
WEIGHTS = {
    "payer":          0.30,   # same payer = very strong signal
    "procedure_code": 0.25,   # same CPT = strong signal
    "insurance_type": 0.15,   # Medicare vs Commercial affects rules
    "diagnosis":      0.10,   # overlapping diagnoses
    "modifier":       0.08,   # same modifiers matter for bundling
    "place_of_service": 0.07, # POS affects coverage
    "carc_code":      0.05,   # same denial reason = highly comparable
}

assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-6, "Weights must sum to 1.0"


def _normalise_payer(name: str) -> str:
    """Coerce payer name variants to a canonical form."""
    n = name.lower()
    if "blue cross" in n or "bcbs" in n:
        return "bcbs"
    if "united" in n or "uhc" in n:
        return "uhc"
    if "aetna" in n:
        return "aetna"
    if "cigna" in n:
        return "cigna"
    if "humana" in n:
        return "humana"
    if "medicare" in n:
        return "medicare"
    if "medicaid" in n:
        return "medicaid"
    return n.strip()


def _jaccard(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


@dataclass
class SimilarityScore:
    claim_id: str
    overall: float
    breakdown: Dict[str, float]
    is_paid: bool
    claim_amount: float
    insurance_type: str
    carc_codes: List[str]


def _get_procedure_codes(claim: JoinedClaim) -> set:
    codes = {sl.cd_ProcedureCode for sl in claim.claim_837.service_lines if sl.cd_ProcedureCode}
    codes |= {sl.pcl_ProcedureCode for sl in claim.claim_835.service_lines if sl.pcl_ProcedureCode}
    return codes


def _get_modifiers(claim: JoinedClaim) -> set:
    mods = set()
    for sl in claim.claim_837.service_lines:
        for m in [sl.cd_Modifier1, sl.cd_Modifier2, sl.cd_Modifier3, sl.cd_Modifier4]:
            if m:
                mods.add(m)
    for sl in claim.claim_835.service_lines:
        for m in [sl.pcl_ProcedureModifier1, sl.pcl_ProcedureModifier2,
                  sl.pcl_ProcedureModifier3, sl.pcl_ProcedureModifier4]:
            if m:
                mods.add(m)
    return mods


def _get_pos(claim: JoinedClaim) -> set:
    pos = set()
    if claim.claim_837.ec_PlaceOfService:
        pos.add(claim.claim_837.ec_PlaceOfService)
    for sl in claim.claim_837.service_lines:
        if sl.cd_PlaceOfService:
            pos.add(sl.cd_PlaceOfService)
    return pos


def compute_similarity(
    target: JoinedClaim,
    candidate: JoinedClaim,
) -> SimilarityScore:
    """Compute a weighted similarity score between two claims."""
    breakdown: Dict[str, float] = {}

    # Payer similarity
    payer_t = _normalise_payer(target.payer_name)
    payer_c = _normalise_payer(candidate.payer_name)
    breakdown["payer"] = 1.0 if payer_t == payer_c else 0.0

    # Procedure code Jaccard
    proc_t = _get_procedure_codes(target)
    proc_c = _get_procedure_codes(candidate)
    breakdown["procedure_code"] = _jaccard(proc_t, proc_c)

    # Insurance type
    breakdown["insurance_type"] = (
        1.0 if target.insurance_type.lower() == candidate.insurance_type.lower() else 0.0
    )

    # Diagnosis Jaccard
    diag_t = set(target.claim_837.all_diagnoses)
    diag_c = set(candidate.claim_837.all_diagnoses)
    # Partial credit for same chapter (first 3 chars of ICD-10)
    chapter_t = {d[:3] for d in diag_t}
    chapter_c = {d[:3] for d in diag_c}
    exact_j = _jaccard(diag_t, diag_c)
    chapter_j = _jaccard(chapter_t, chapter_c)
    breakdown["diagnosis"] = 0.7 * exact_j + 0.3 * chapter_j

    # Modifier Jaccard
    mod_t = _get_modifiers(target)
    mod_c = _get_modifiers(candidate)
    breakdown["modifier"] = _jaccard(mod_t, mod_c)

    # Place of service
    pos_t = _get_pos(target)
    pos_c = _get_pos(candidate)
    breakdown["place_of_service"] = _jaccard(pos_t, pos_c)

    # CARC code overlap (only meaningful for denied claims)
    carc_t = set(target.claim_835.carc_codes)
    carc_c = set(candidate.claim_835.carc_codes)
    breakdown["carc_code"] = _jaccard(carc_t, carc_c) if carc_t and carc_c else 0.5

    # Weighted sum
    overall = sum(WEIGHTS[k] * v for k, v in breakdown.items())

    return SimilarityScore(
        claim_id=candidate.claim_id,
        overall=round(overall, 4),
        breakdown=breakdown,
        is_paid=candidate.claim_835.pc_ClaimPaid > 0,
        claim_amount=candidate.claim_835.pc_ClaimAmount,
        insurance_type=candidate.insurance_type,
        carc_codes=candidate.claim_835.carc_codes,
    )


def find_similar_claims(
    target: JoinedClaim,
    historical: List[JoinedClaim],
    top_k: int = 10,
    min_similarity: float = 0.30,
) -> List[SimilarityScore]:
    """Return top-k most similar historical claims above the similarity threshold."""
    scores = [
        compute_similarity(target, h)
        for h in historical
        if h.claim_id != target.claim_id
    ]
    scores = [s for s in scores if s.overall >= min_similarity]
    scores.sort(key=lambda s: s.overall, reverse=True)
    return scores[:top_k]


def compute_paid_rate(scores: List[SimilarityScore]) -> float:
    """What fraction of similar historical claims were paid?"""
    if not scores:
        return 0.0
    paid = sum(1 for s in scores if s.is_paid)
    return round(paid / len(scores), 3)


def identify_payer_pattern(
    payer: str,
    procedure_codes: List[str],
    historical: List[JoinedClaim],
) -> Dict:
    """Identify denial rate for a specific payer+procedure combination."""
    relevant = [
        h for h in historical
        if _normalise_payer(h.payer_name) == _normalise_payer(payer)
        and bool(
            _get_procedure_codes(h) & set(procedure_codes)
        )
    ]
    if not relevant:
        return {"denial_rate": None, "sample_size": 0}

    denied = [h for h in relevant if h.claim_835.is_denied]
    denial_rate = round(len(denied) / len(relevant), 3)

    # Most common CARC among denied
    carc_counts: Dict[str, int] = {}
    for h in denied:
        for c in h.claim_835.carc_codes:
            carc_counts[c] = carc_counts.get(c, 0) + 1
    dominant_carc = max(carc_counts, key=carc_counts.get) if carc_counts else None

    return {
        "payer": payer,
        "procedure_codes": procedure_codes,
        "total_claims": len(relevant),
        "denied_claims": len(denied),
        "denial_rate": denial_rate,
        "dominant_carc": dominant_carc,
        "sample_size": len(relevant),
    }


def format_historical_context_for_prompt(
    scores: List[SimilarityScore],
    historical: List[JoinedClaim],
) -> List[Dict]:
    """Produce a condensed list suitable for LLM consumption."""
    claim_map = {h.claim_id: h for h in historical}
    result = []
    for s in scores:
        h = claim_map.get(s.claim_id)
        if not h:
            continue
        result.append({
            "claim_id": s.claim_id,
            "similarity_score": s.overall,
            "similarity_breakdown": s.breakdown,
            "status": "paid" if s.is_paid else "denied",
            "amount": s.claim_amount,
            "insurance_type": s.insurance_type,
            "carc_codes": s.carc_codes,
            "payer": h.payer_name,
            "procedure_codes": list(_get_procedure_codes(h)),
            "principal_diagnosis": h.claim_837.ec_PrincipalDiagnosis,
        })
    return result
