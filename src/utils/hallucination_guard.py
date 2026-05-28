"""
Hallucination Prevention Layer  (Phase 4)
==========================================
Implements seven safeguards between the LLM output and the final result:

  1. JSON schema validation      — required keys + type checks
  2. Rules-first override        — deterministic signals can veto LLM verdict
  3. Confidence thresholds       — low-confidence LLM → needs_review
  4. LLM fallback mode           — rules-only output when LLM unavailable
  5. Evidence grounding          — evidence cross-checked against claim fields
  6. Low-temperature enforcement — enforced at call-site (Temp=0.05)
  7. Invalid JSON recovery       — multi-stage repair before giving up

All functions are pure (no side effects) so they are testable without an LLM.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from src.models import JoinedClaim
from src.utils.claim_parser import enrich_claim_dict

logger = logging.getLogger(__name__)

# ── Minimum confidence below which we always return needs_review ─────────────
MIN_LLM_CONFIDENCE_THRESHOLD = 0.45

# ── Required keys in a valid RCA response ────────────────────────────────────
RCA_REQUIRED_KEYS = {
    "claim_id",
    "denial_root_cause",
    "carc_interpretation",
    "recoverability",
    "supporting_evidence",
    "recommended_action",
}

RECOVERABILITY_REQUIRED_KEYS = {"verdict", "confidence", "rationale"}
VALID_VERDICTS = {"recoverable", "not_recoverable", "needs_review"}

# ── Safe fallback response ────────────────────────────────────────────────────
def safe_fallback(claim_id: str, reason: str = "insufficient confidence") -> Dict[str, Any]:
    """
    Return a safe, rules-compliant fallback when the LLM output cannot be trusted.

    Healthcare billing prefers a false positive (unnecessary manual review) over
    a false negative (abandoning a recoverable claim without appeal).
    """
    return {
        "claim_id":          claim_id,
        "denial_root_cause": "Unable to determine automatically — manual review required.",
        "carc_interpretation": {
            "code": "unknown", "category": "unknown", "meaning": "unknown"
        },
        "recoverability": {
            "verdict":    "needs_review",
            "confidence": 0.0,
            "rationale":  reason,
        },
        "supporting_evidence":   [],
        "recommended_action":    "Escalate to senior billing staff for manual review.",
        "appeal_talking_points": [],
        "risk_flags":            ["automated_analysis_failed"],
        "_hallucination_guard":  {"triggered": True, "reason": reason},
    }


# ── JSON recovery ─────────────────────────────────────────────────────────────

def recover_json(raw: str) -> Optional[Dict[str, Any]]:
    """
    Multi-stage JSON repair pipeline.

    Stages:
      1. Direct parse.
      2. Strip markdown fences.
      3. Extract first {...} block.
      4. Fix common LLM JSON errors (trailing commas, single quotes).
      5. Give up → return None.
    """
    text = raw.strip()

    # Stage 1: direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Stage 2: strip markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*```$",          "", text, flags=re.MULTILINE)
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Stage 3: extract first { ... } block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Stage 4: fix trailing commas and single-quote keys
    repaired = re.sub(r",\s*([}\]])", r"\1", text)           # trailing commas
    repaired = re.sub(r"'([^']+)':", r'"\1":', repaired)     # single-quoted keys
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        pass

    logger.warning("JSON recovery failed after 4 stages. Raw length: %d", len(raw))
    return None


# ── Schema validation ─────────────────────────────────────────────────────────

def validate_rca_schema(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate an RCA response dict against the required schema.

    Returns (is_valid, list_of_errors).
    """
    errors: List[str] = []

    # Required top-level keys
    for key in RCA_REQUIRED_KEYS:
        if key not in data:
            errors.append(f"Missing required key: '{key}'")

    # carc_interpretation structure
    carc_interp = data.get("carc_interpretation", {})
    if not isinstance(carc_interp, dict):
        errors.append("'carc_interpretation' must be a dict")
    elif not carc_interp.get("code"):
        errors.append("'carc_interpretation.code' is empty")

    # recoverability structure
    rec = data.get("recoverability", {})
    if not isinstance(rec, dict):
        errors.append("'recoverability' must be a dict")
    else:
        for k in RECOVERABILITY_REQUIRED_KEYS:
            if k not in rec:
                errors.append(f"'recoverability' missing key: '{k}'")

        verdict = rec.get("verdict", "")
        if verdict not in VALID_VERDICTS:
            errors.append(
                f"'recoverability.verdict' invalid: '{verdict}'. "
                f"Must be one of {VALID_VERDICTS}"
            )

        conf = rec.get("confidence")
        if conf is not None:
            try:
                conf_f = float(conf)
                if not (0.0 <= conf_f <= 1.0):
                    errors.append(f"'recoverability.confidence' out of range: {conf_f}")
            except (TypeError, ValueError):
                errors.append(f"'recoverability.confidence' not numeric: {conf!r}")

    return len(errors) == 0, errors


# ── Rules-first overrides ─────────────────────────────────────────────────────

def apply_rules_overrides(
    data:  Dict[str, Any],
    claim: JoinedClaim,
) -> Dict[str, Any]:
    """
    Apply deterministic rule checks that can override the LLM verdict.

    These cover cases where the LLM has likely hallucinated because the
    answer is unambiguous from the structured claim fields.

    Returns the (possibly modified) data dict with override flags logged.
    """
    enriched = enrich_claim_dict(claim)
    computed = enriched.get("computed", {})
    overrides_applied: List[str] = []
    rec = data.get("recoverability", {})

    # Override 1: Auth present + CARC 197 → always recoverable
    primary_carc = claim.claim_835.carc_codes[0] if claim.claim_835.carc_codes else ""
    if primary_carc == "197" and computed.get("has_prior_auth_on_837"):
        if rec.get("verdict") != "recoverable":
            rec["verdict"]   = "recoverable"
            rec["confidence"] = max(float(rec.get("confidence", 0)), 0.90)
            rec["rationale"]  = (
                "[Rule override] Prior authorization exists in the 837 submission "
                "despite CARC 197. This is a payer-side system error."
            )
            overrides_applied.append("auth_present_carc197_override")

    # Override 2: Truly not late → CARC 29 cannot stand
    if primary_carc == "29" and computed.get("is_late_filing") is False:
        if rec.get("verdict") == "not_recoverable":
            rec["verdict"]   = "recoverable"
            rec["confidence"] = max(float(rec.get("confidence", 0)), 0.85)
            rec["rationale"]  = (
                "[Rule override] Claim was filed within the applicable timely filing "
                "window for this payer. The CARC 29 denial is likely a payer error."
            )
            overrides_applied.append("not_truly_late_carc29_override")

    # Override 3: Replacement claim (freq=7) denied as dup → recoverable
    freq = claim.claim_837.ec_ClaimFrequency
    if primary_carc in ("18", "97") and freq == "7":
        if rec.get("verdict") == "not_recoverable":
            rec["verdict"]   = "recoverable"
            rec["confidence"] = max(float(rec.get("confidence", 0)), 0.85)
            rec["rationale"]  = (
                "[Rule override] Claim frequency = 7 (replacement). "
                "A replacement claim should not be denied as a duplicate."
            )
            overrides_applied.append("replacement_wrongly_denied_override")

    # Override 4: Low LLM confidence → force needs_review
    conf = float(rec.get("confidence", 1.0))
    if conf < MIN_LLM_CONFIDENCE_THRESHOLD and rec.get("verdict") != "needs_review":
        original_verdict = rec.get("verdict")
        rec["verdict"]  = "needs_review"
        rec["rationale"] = (
            f"[Rule override] LLM confidence {conf:.2f} is below threshold "
            f"{MIN_LLM_CONFIDENCE_THRESHOLD}. Original verdict '{original_verdict}' "
            f"overridden to needs_review for safety."
        )
        overrides_applied.append(f"low_confidence_override (conf={conf:.2f})")

    data["recoverability"] = rec
    if overrides_applied:
        data.setdefault("_hallucination_guard", {})["overrides"] = overrides_applied
        logger.info(
            "Claim %s: rules overrides applied: %s",
            data.get("claim_id", "?"),
            overrides_applied,
        )
    return data


# ── Evidence grounding check ──────────────────────────────────────────────────

def ground_evidence(
    data:  Dict[str, Any],
    claim: JoinedClaim,
) -> Dict[str, Any]:
    """
    Cross-check that cited field values in supporting_evidence actually exist
    in the claim.  Flag any that look hallucinated.
    """
    evidence = data.get("supporting_evidence", [])
    if not evidence:
        return data

    claim_dict = claim.to_dict()
    flat_values = _flatten_values(claim_dict)
    grounding_issues: List[str] = []

    for item in evidence:
        if isinstance(item, dict):
            field = str(item.get("field", ""))
            value = str(item.get("value", ""))
        elif isinstance(item, str):
            # Legacy string format
            field, value = item, ""
        else:
            continue

        # Check if the field name exists anywhere in the flattened claim
        if field and not _field_exists(field, claim_dict):
            grounding_issues.append(f"unrecognised field '{field}'")
            logger.debug("Evidence grounding: field '%s' not found in claim", field)

    if grounding_issues:
        data.setdefault("_hallucination_guard", {})["grounding_issues"] = grounding_issues

    return data


def _flatten_values(d: Any, prefix: str = "") -> Dict[str, Any]:
    """Recursively flatten nested dicts for field lookup."""
    result = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else k
            result[key] = v
            result.update(_flatten_values(v, key))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            result.update(_flatten_values(v, f"{prefix}[{i}]"))
    return result


def _field_exists(field_name: str, claim_dict: Dict) -> bool:
    """Check if a field name (as a substring) appears in the claim dict keys."""
    # Normalise: strip prefix markers (ec_, pc_, pcl_) for looser matching
    normalised = field_name.lower().lstrip("_")
    flat = _flatten_values(claim_dict)
    for key in flat:
        if normalised in key.lower():
            return True
    return False


# ── Master validation pipeline ────────────────────────────────────────────────

def validate_and_repair(
    raw_response:   str,
    claim:          JoinedClaim,
    claim_id:       str,
) -> Tuple[Dict[str, Any], bool]:
    """
    Full validation pipeline.  Returns (result_dict, is_trustworthy).

    Steps:
      1. JSON recovery
      2. Schema validation
      3. Rules overrides
      4. Evidence grounding
      5. Fallback if unrecoverable
    """
    # Step 1: JSON recovery
    parsed = recover_json(raw_response)
    if parsed is None:
        logger.error("Claim %s: JSON recovery failed — using safe fallback", claim_id)
        return safe_fallback(claim_id, "JSON parse failed after all repair attempts"), False

    # Step 2: Schema validation
    is_valid, schema_errors = validate_rca_schema(parsed)
    if not is_valid:
        logger.warning(
            "Claim %s: schema validation failed (%d errors): %s",
            claim_id, len(schema_errors), schema_errors[:3],
        )
        # Attempt to fill missing keys with safe defaults
        parsed = _fill_defaults(parsed, claim_id)
        is_valid, _ = validate_rca_schema(parsed)
        if not is_valid:
            return safe_fallback(claim_id, f"Schema validation: {schema_errors[0]}"), False

    # Ensure claim_id is set correctly
    parsed["claim_id"] = claim_id

    # Step 3: Rules overrides (deterministic facts override LLM)
    try:
        parsed = apply_rules_overrides(parsed, claim)
    except Exception as exc:
        logger.warning("Rules override failed for %s: %s", claim_id, exc)

    # Step 4: Evidence grounding
    try:
        parsed = ground_evidence(parsed, claim)
    except Exception as exc:
        logger.warning("Evidence grounding failed for %s: %s", claim_id, exc)

    return parsed, True


def _fill_defaults(data: Dict[str, Any], claim_id: str) -> Dict[str, Any]:
    """Fill missing required keys with safe defaults."""
    data.setdefault("claim_id",          claim_id)
    data.setdefault("denial_root_cause", "Automated analysis incomplete.")
    data.setdefault("carc_interpretation", {
        "code": "unknown", "category": "unknown", "meaning": "See CARC reference"
    })
    data.setdefault("recoverability", {
        "verdict": "needs_review", "confidence": 0.0, "rationale": "Incomplete LLM output"
    })
    data.setdefault("supporting_evidence",   [])
    data.setdefault("recommended_action",    "Manual review required.")
    data.setdefault("appeal_talking_points", [])
    data.setdefault("risk_flags",            ["incomplete_llm_output"])
    return data
