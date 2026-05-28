"""
Claim parser: converts raw dict/JSON into typed dataclass objects.
Also handles timely-filing date calculations and pre-analysis enrichment.
"""

from __future__ import annotations
import json
import logging
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

from src.models import (
    AdjustmentLine,
    Claim835,
    Claim837,
    JoinedClaim,
    Payment835,
    ServiceLine835,
    ServiceLine837,
)
from src.domain_knowledge import (
    CARC_CODES,
    RARC_CODES,
    TIMELY_FILING_LIMITS,
    PAYER_FILING_LIMITS,
    DELAY_REASON_CODES,
    CLAIM_FREQUENCY_CODES,
    AUTH_REQUIRED_PROCEDURES,
)

logger = logging.getLogger(__name__)


def _parse_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y%m%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _days_between(d1: Optional[str], d2: Optional[str]) -> Optional[int]:
    a, b = _parse_date(d1), _parse_date(d2)
    if a and b:
        return (b - a).days
    return None


# ─────────────────────────────────────────────
# Parse raw dicts -> typed models
# ─────────────────────────────────────────────

def parse_adjustment(raw: Dict[str, Any]) -> AdjustmentLine:
    return AdjustmentLine(
        pcla_AdjustmentGroup=raw.get("pcla_AdjustmentGroup", raw.get("group", "")),
        pcla_AdjustmentReason=str(raw.get("pcla_AdjustmentReason", raw.get("carc", ""))),
        pcla_AdjustmentAmount=float(raw.get("pcla_AdjustmentAmount", raw.get("amount", 0))),
        pcla_AdjustmentQty=raw.get("pcla_AdjustmentQty", raw.get("qty")),
    )


def parse_service_line_835(raw: Dict[str, Any]) -> ServiceLine835:
    adjustments = [parse_adjustment(a) for a in raw.get("adjustments", [])]
    return ServiceLine835(
        pcl_ProcedureCode=raw.get("pcl_ProcedureCode", raw.get("procedure_code", "")),
        pcl_ChargedAmount=float(raw.get("pcl_ChargedAmount", raw.get("charged", 0))),
        pcl_PaidAmount=float(raw.get("pcl_PaidAmount", raw.get("paid", 0))),
        pcl_AllowedAmount=raw.get("pcl_AllowedAmount", raw.get("allowed")),
        pcl_ProcedureModifier1=raw.get("pcl_ProcedureModifier1", (raw.get("modifiers") or [None])[0]),
        pcl_ProcedureModifier2=raw.get("pcl_ProcedureModifier2"),
        pcl_ProcedureModifier3=raw.get("pcl_ProcedureModifier3"),
        pcl_ProcedureModifier4=raw.get("pcl_ProcedureModifier4"),
        pcl_ServiceDate=raw.get("pcl_ServiceDate", raw.get("service_date")),
        pcl_RemarkCodes=raw.get("pcl_RemarkCodes", raw.get("remark_codes")),
        pcl_RevenueCode=raw.get("pcl_RevenueCode", raw.get("revenue_code")),
        adjustments=adjustments,
    )


def parse_claim_835(raw: Dict[str, Any]) -> Claim835:
    service_lines_raw = raw.get("service_lines", [])
    # Also handle flat 835 dicts (like sample claims A-D)
    if not service_lines_raw and raw.get("pcl_ProcedureCode"):
        adj_raw = {
            "pcla_AdjustmentGroup": raw.get("pcla_AdjustmentGroup", "CO"),
            "pcla_AdjustmentReason": raw.get("pcla_AdjustmentReason", ""),
            "pcla_AdjustmentAmount": raw.get("pcla_AdjustmentAmount", raw.get("pc_ClaimAmount", 0)),
        }
        sl_raw = {
            "pcl_ProcedureCode": raw.get("pcl_ProcedureCode", ""),
            "pcl_ChargedAmount": raw.get("pcl_ChargedAmount", raw.get("pc_ClaimAmount", 0)),
            "pcl_PaidAmount": raw.get("pcl_PaidAmount", 0),
            "pcl_AllowedAmount": raw.get("pcl_AllowedAmount"),
            "pcl_ProcedureModifier1": raw.get("pcl_ProcedureModifier1"),
            "pcl_RemarkCodes": raw.get("pcl_RemarkCodes"),
            "adjustments": [adj_raw],
        }
        service_lines_raw = [sl_raw]

    return Claim835(
        pc_ClaimID=raw.get("pc_ClaimID", ""),
        pc_ClaimStatus=str(raw.get("pc_ClaimStatus", "4")),
        pc_ClaimAmount=float(raw.get("pc_ClaimAmount", 0)),
        pc_ClaimPaid=float(raw.get("pc_ClaimPaid", 0)),
        pc_InsuranceType=raw.get("pc_InsuranceType", "Commercial"),
        pc_ReceivedDate=raw.get("pc_ReceivedDate"),
        pc_StatementBegin=raw.get("pc_StatementBegin"),
        pc_StatementEnd=raw.get("pc_StatementEnd"),
        pc_PatientResponsibility=raw.get("pc_PatientResponsibility"),
        pc_PriorAuthNum=raw.get("pc_PriorAuthNum"),
        pc_PatientLast=raw.get("pc_PatientLast"),
        pc_PatientFirst=raw.get("pc_PatientFirst"),
        pc_RenderingID=raw.get("pc_RenderingID"),
        pc_PayersClaimID=raw.get("pc_PayersClaimID"),
        pc_ClaimFrequency=raw.get("pc_ClaimFrequency"),
        service_lines=[parse_service_line_835(sl) for sl in service_lines_raw],
    )


def parse_service_line_837(raw: Dict[str, Any]) -> ServiceLine837:
    mods = raw.get("modifiers", [])
    return ServiceLine837(
        cd_ProcedureCode=raw.get("cd_ProcedureCode", raw.get("procedure_code", "")),
        cd_Amount=float(raw.get("cd_Amount", raw.get("amount", 0))),
        cd_Quantity=raw.get("cd_Quantity", raw.get("quantity")),
        cd_Modifier1=raw.get("cd_Modifier1", raw.get("modifier1", mods[0] if mods else None)),
        cd_Modifier2=raw.get("cd_Modifier2", raw.get("modifier2", mods[1] if len(mods) > 1 else None)),
        cd_Modifier3=raw.get("cd_Modifier3"),
        cd_Modifier4=raw.get("cd_Modifier4"),
        cd_PlaceOfService=raw.get("cd_PlaceOfService", raw.get("place_of_service")),
        cd_ServiceDateFrom=raw.get("cd_ServiceDateFrom", raw.get("service_date_from")),
        cd_ServiceDateTo=raw.get("cd_ServiceDateTo", raw.get("service_date_to")),
        cd_DiagPointer1=raw.get("cd_DiagPointer1", raw.get("diag_pointer1")),
        cd_DiagPointer2=raw.get("cd_DiagPointer2"),
        cd_DiagPointer3=raw.get("cd_DiagPointer3"),
        cd_DiagPointer4=raw.get("cd_DiagPointer4"),
        cd_RevenueCode=raw.get("cd_RevenueCode", raw.get("revenue_code")),
        cd_PriorAuthNo=raw.get("cd_PriorAuthNo", raw.get("prior_auth")),
        cd_NonCovered=raw.get("cd_NonCovered"),
        cd_EmergencyIndicator=raw.get("cd_EmergencyIndicator", raw.get("emergency")),
    )


def parse_claim_837(raw: Dict[str, Any]) -> Claim837:
    service_lines_raw = raw.get("service_lines", [])
    # Flat dicts (sample claims)
    if not service_lines_raw and raw.get("ec_ClaimNo"):
        sl_raw = {
            "cd_ProcedureCode": raw.get("cd_ProcedureCode", ""),
            "cd_Amount": raw.get("ec_Amount", 0),
            "cd_PlaceOfService": raw.get("ec_PlaceOfService"),
            "cd_ServiceDateFrom": raw.get("ec_ServiceDateFrom"),
            "cd_PriorAuthNo": raw.get("ec_PriorAuthorization"),
        }
        if sl_raw["cd_ProcedureCode"]:
            service_lines_raw = [sl_raw]

    return Claim837(
        ec_ClaimNo=raw.get("ec_ClaimNo", ""),
        ec_Amount=float(raw.get("ec_Amount", 0)),
        ec_PayerName=raw.get("ec_PayerName", ""),
        ec_InsuranceType=raw.get("ec_InsuranceType", "Commercial"),
        ec_ServiceDateFrom=raw.get("ec_ServiceDateFrom", ""),
        ec_PrincipalDiagnosis=raw.get("ec_PrincipalDiagnosis", ""),
        ec_BillProvNPI=raw.get("ec_BillProvNPI", ""),
        ec_PayerID=raw.get("ec_PayerID"),
        ec_ServiceDateTo=raw.get("ec_ServiceDateTo"),
        ec_Diag2=raw.get("ec_Diag2"),
        ec_Diag3=raw.get("ec_Diag3"),
        ec_Diag4=raw.get("ec_Diag4"),
        ec_Diag5=raw.get("ec_Diag5"),
        ec_RendProvNPI=raw.get("ec_RendProvNPI"),
        ec_RendProvSpecialty=raw.get("ec_RendProvSpecialty"),
        ec_PriorAuthorization=raw.get("ec_PriorAuthorization"),
        ec_PlaceOfService=raw.get("ec_PlaceOfService"),
        ec_TypeOfBill=raw.get("ec_TypeOfBill"),
        ec_ClaimFrequency=raw.get("ec_ClaimFrequency", "1"),
        ec_DelayReasonCode=raw.get("ec_DelayReasonCode"),
        ec_SubscriberID=raw.get("ec_SubscriberID"),
        ec_PatientRelationship=raw.get("ec_PatientRelationship"),
        service_lines=[parse_service_line_837(sl) for sl in service_lines_raw],
    )


def join_claims(raw_835: Dict, raw_837: Dict) -> JoinedClaim:
    """Parse and join a raw 835+837 dict pair."""
    claim_835 = parse_claim_835(raw_835)
    claim_837 = parse_claim_837(raw_837)
    return JoinedClaim(claim_835=claim_835, claim_837=claim_837)


def load_claims_from_json(path: str) -> List[JoinedClaim]:
    """Load a list of joined claims from a JSON file."""
    with open(path) as f:
        data = json.load(f)
    claims = []
    for item in data:
        try:
            jc = join_claims(item["claim_835"], item["claim_837"])
            claims.append(jc)
        except Exception as e:
            logger.warning("Failed to parse claim: %s", e)
    return claims


# ─────────────────────────────────────────────
# Pre-analysis enrichment (rules-based layer)
# ─────────────────────────────────────────────

def compute_timely_filing_days(claim: JoinedClaim) -> Optional[int]:
    """Return days from service date to received date, or None if data missing."""
    return _days_between(
        claim.claim_837.ec_ServiceDateFrom,
        claim.claim_835.pc_ReceivedDate,
    )


def get_filing_limit(claim: JoinedClaim) -> int:
    """Return the applicable timely filing limit in days."""
    # Payer-specific overrides take precedence
    payer_id = (claim.claim_837.ec_PayerID or "").upper()
    if payer_id in PAYER_FILING_LIMITS:
        return PAYER_FILING_LIMITS[payer_id]
    ins_type = claim.insurance_type
    return TIMELY_FILING_LIMITS.get(ins_type, 180)  # default 180 days commercial


def is_truly_late_filing(claim: JoinedClaim) -> Optional[bool]:
    """Determine if CARC 29 is valid (was the claim actually filed late?)."""
    days = compute_timely_filing_days(claim)
    if days is None:
        return None
    limit = get_filing_limit(claim)
    return days > limit


def get_carc_context(carc_codes: List[str]) -> str:
    """Format CARC code info for inclusion in the prompt."""
    lines = []
    for code in carc_codes:
        if code in CARC_CODES:
            cat, desc, rec = CARC_CODES[code]
            lines.append(f"CARC {code} [{cat}]: {desc} | Typical recoverability: {rec}")
        else:
            lines.append(f"CARC {code}: (code not in reference – check X12 guide)")
    return "\n".join(lines) if lines else "No CARC codes available"


def get_rarc_context(remark_codes_str: Optional[str]) -> str:
    """Format RARC info for prompt inclusion."""
    if not remark_codes_str:
        return "No RARC codes present"
    codes = remark_codes_str.replace(",", " ").split()
    lines = []
    for code in codes:
        code = code.strip()
        if code in RARC_CODES:
            lines.append(f"RARC {code}: {RARC_CODES[code]}")
        else:
            lines.append(f"RARC {code}: (see X12 RARC guide)")
    return "\n".join(lines) if lines else "No RARC codes present"


def enrich_claim_dict(claim: JoinedClaim) -> Dict[str, Any]:
    """Add computed fields to the claim dict before sending to the LLM."""
    d = claim.to_dict()

    # Timely filing calculation
    days_to_file = compute_timely_filing_days(claim)
    filing_limit = get_filing_limit(claim)
    d["computed"] = {
        "days_service_to_received": days_to_file,
        "applicable_filing_limit_days": filing_limit,
        "is_late_filing": is_truly_late_filing(claim),
        "has_delay_reason_code": bool(claim.claim_837.ec_DelayReasonCode),
        "delay_reason_description": DELAY_REASON_CODES.get(
            claim.claim_837.ec_DelayReasonCode or "", None
        ),
        "has_prior_auth_on_837": bool(claim.claim_837.ec_PriorAuthorization),
        "has_prior_auth_on_835": bool(claim.claim_835.pc_PriorAuthNum),
        "claim_frequency_description": CLAIM_FREQUENCY_CODES.get(
            claim.claim_837.ec_ClaimFrequency or "1", "Original claim"
        ),
        "procedure_requires_auth": any(
            sl.cd_ProcedureCode in AUTH_REQUIRED_PROCEDURES
            for sl in claim.claim_837.service_lines
        ),
    }
    return d
