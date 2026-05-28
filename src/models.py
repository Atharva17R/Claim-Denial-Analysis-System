"""
Data models for EDI 835/837 claim data.
All fields follow the naming conventions from the EDI schema CSVs.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List
from enum import Enum


class ClaimStatus(str, Enum):
    PROCESSED_PRIMARY = "1"
    PROCESSED_SECONDARY = "2"
    PROCESSED_TERTIARY = "3"
    DENIED = "4"
    PROCESSED_PRIMARY_FORWARDED = "19"
    REVERSAL = "22"


class AdjustmentGroup(str, Enum):
    CO = "CO"   # Contractual Obligation – provider eats this
    PR = "PR"   # Patient Responsibility
    OA = "OA"   # Other Adjustment
    PI = "PI"   # Payer Initiated
    CR = "CR"   # Correction / Reversal


class InsuranceType(str, Enum):
    MEDICARE = "Medicare"
    MEDICAID = "Medicaid"
    COMMERCIAL = "Commercial"
    TRICARE = "Tricare"
    WORKERS_COMP = "Workers Comp"


# ─────────────────────────────────────────────
# 835 – Remittance Advice
# ─────────────────────────────────────────────

@dataclass
class AdjustmentLine:
    """pcla_ fields – one per adjustment within a service line."""
    pcla_AdjustmentGroup: str
    pcla_AdjustmentReason: str          # CARC code
    pcla_AdjustmentAmount: float
    pcla_AdjustmentQty: Optional[float] = None


@dataclass
class ServiceLine835:
    """pcl_ fields – one service line in a remittance claim."""
    pcl_ProcedureCode: str
    pcl_ChargedAmount: float
    pcl_PaidAmount: float
    pcl_AllowedAmount: Optional[float] = None
    pcl_ProcedureModifier1: Optional[str] = None
    pcl_ProcedureModifier2: Optional[str] = None
    pcl_ProcedureModifier3: Optional[str] = None
    pcl_ProcedureModifier4: Optional[str] = None
    pcl_ServiceDate: Optional[str] = None
    pcl_RemarkCodes: Optional[str] = None      # RARC codes, space-separated
    pcl_RevenueCode: Optional[str] = None
    adjustments: List[AdjustmentLine] = field(default_factory=list)


@dataclass
class Claim835:
    """pc_ fields – one claim within a remittance."""
    pc_ClaimID: str
    pc_ClaimStatus: str
    pc_ClaimAmount: float
    pc_ClaimPaid: float
    pc_InsuranceType: str
    pc_ReceivedDate: Optional[str] = None
    pc_StatementBegin: Optional[str] = None
    pc_StatementEnd: Optional[str] = None
    pc_PatientResponsibility: Optional[float] = None
    pc_PriorAuthNum: Optional[str] = None
    pc_PatientLast: Optional[str] = None
    pc_PatientFirst: Optional[str] = None
    pc_RenderingID: Optional[str] = None
    pc_PayersClaimID: Optional[str] = None
    pc_ClaimFrequency: Optional[str] = None
    service_lines: List[ServiceLine835] = field(default_factory=list)

    @property
    def is_denied(self) -> bool:
        return self.pc_ClaimStatus == "4"

    @property
    def total_denied_amount(self) -> float:
        return sum(
            adj.pcla_AdjustmentAmount
            for sl in self.service_lines
            for adj in sl.adjustments
        )

    @property
    def carc_codes(self) -> List[str]:
        return list({
            adj.pcla_AdjustmentReason
            for sl in self.service_lines
            for adj in sl.adjustments
        })


@dataclass
class Payment835:
    """cp_ fields – the top-level remittance payment."""
    cp_PayerName: str
    cp_PaymentAmount: float
    cp_PayerID: str
    cp_PayeeName: str
    cp_TotalClaimCount: Optional[int] = None
    cp_TotalDeniedChargeAmount: Optional[float] = None
    cp_TotalClaimChargeAmount: Optional[float] = None
    cp_EffectiveDate: Optional[str] = None
    cp_PaymentMethod: Optional[str] = None
    claims: List[Claim835] = field(default_factory=list)


# ─────────────────────────────────────────────
# 837 – Claim Submission
# ─────────────────────────────────────────────

@dataclass
class ServiceLine837:
    """cd_ fields – one procedure line on the original claim."""
    cd_ProcedureCode: str
    cd_Amount: float
    cd_Quantity: Optional[float] = None
    cd_Modifier1: Optional[str] = None
    cd_Modifier2: Optional[str] = None
    cd_Modifier3: Optional[str] = None
    cd_Modifier4: Optional[str] = None
    cd_PlaceOfService: Optional[str] = None
    cd_ServiceDateFrom: Optional[str] = None
    cd_ServiceDateTo: Optional[str] = None
    cd_DiagPointer1: Optional[str] = None
    cd_DiagPointer2: Optional[str] = None
    cd_DiagPointer3: Optional[str] = None
    cd_DiagPointer4: Optional[str] = None
    cd_RevenueCode: Optional[str] = None
    cd_PriorAuthNo: Optional[str] = None
    cd_NonCovered: Optional[str] = None
    cd_EmergencyIndicator: Optional[str] = None


@dataclass
class Claim837:
    """ec_ fields – the original claim submission."""
    ec_ClaimNo: str
    ec_Amount: float
    ec_PayerName: str
    ec_InsuranceType: str
    ec_ServiceDateFrom: str
    ec_PrincipalDiagnosis: str
    ec_BillProvNPI: str
    ec_PayerID: Optional[str] = None
    ec_ServiceDateTo: Optional[str] = None
    ec_Diag2: Optional[str] = None
    ec_Diag3: Optional[str] = None
    ec_Diag4: Optional[str] = None
    ec_Diag5: Optional[str] = None
    ec_RendProvNPI: Optional[str] = None
    ec_RendProvSpecialty: Optional[str] = None
    ec_PriorAuthorization: Optional[str] = None
    ec_PlaceOfService: Optional[str] = None
    ec_TypeOfBill: Optional[str] = None
    ec_ClaimFrequency: Optional[str] = None
    ec_DelayReasonCode: Optional[str] = None
    ec_SubscriberID: Optional[str] = None
    ec_PatientRelationship: Optional[str] = None
    service_lines: List[ServiceLine837] = field(default_factory=list)

    @property
    def all_diagnoses(self) -> List[str]:
        diags = [self.ec_PrincipalDiagnosis]
        for d in [self.ec_Diag2, self.ec_Diag3, self.ec_Diag4, self.ec_Diag5]:
            if d:
                diags.append(d)
        return diags


# ─────────────────────────────────────────────
# Joined claim – used as the AI system's input
# ─────────────────────────────────────────────

@dataclass
class JoinedClaim:
    """Combined 835 + 837 data for a single claim – the unit the AI analyses."""
    claim_835: Claim835
    claim_837: Claim837

    @property
    def claim_id(self) -> str:
        return self.claim_835.pc_ClaimID

    @property
    def payer_name(self) -> str:
        return self.claim_837.ec_PayerName

    @property
    def insurance_type(self) -> str:
        return self.claim_835.pc_InsuranceType

    @property
    def is_denied(self) -> bool:
        return self.claim_835.is_denied

    def to_dict(self) -> dict:
        """Flatten to a dict suitable for JSON serialisation / LLM context."""
        claim = self.claim_835
        original = self.claim_837
        service_lines_835 = [
            {
                "procedure_code": sl.pcl_ProcedureCode,
                "charged": sl.pcl_ChargedAmount,
                "paid": sl.pcl_PaidAmount,
                "allowed": sl.pcl_AllowedAmount,
                "modifiers": list(filter(None, [
                    sl.pcl_ProcedureModifier1, sl.pcl_ProcedureModifier2,
                    sl.pcl_ProcedureModifier3, sl.pcl_ProcedureModifier4
                ])),
                "service_date": sl.pcl_ServiceDate,
                "remark_codes": sl.pcl_RemarkCodes,
                "revenue_code": sl.pcl_RevenueCode,
                "adjustments": [
                    {
                        "group": a.pcla_AdjustmentGroup,
                        "carc": a.pcla_AdjustmentReason,
                        "amount": a.pcla_AdjustmentAmount,
                        "qty": a.pcla_AdjustmentQty,
                    }
                    for a in sl.adjustments
                ],
            }
            for sl in claim.service_lines
        ]
        service_lines_837 = [
            {
                "procedure_code": sl.cd_ProcedureCode,
                "amount": sl.cd_Amount,
                "quantity": sl.cd_Quantity,
                "modifiers": list(filter(None, [
                    sl.cd_Modifier1, sl.cd_Modifier2,
                    sl.cd_Modifier3, sl.cd_Modifier4
                ])),
                "place_of_service": sl.cd_PlaceOfService,
                "service_date_from": sl.cd_ServiceDateFrom,
                "service_date_to": sl.cd_ServiceDateTo,
                "diag_pointers": list(filter(None, [
                    sl.cd_DiagPointer1, sl.cd_DiagPointer2,
                    sl.cd_DiagPointer3, sl.cd_DiagPointer4
                ])),
                "revenue_code": sl.cd_RevenueCode,
                "prior_auth": sl.cd_PriorAuthNo,
                "emergency": sl.cd_EmergencyIndicator,
            }
            for sl in original.service_lines
        ]
        return {
            "claim_id": self.claim_id,
            "remittance_835": {
                "claim_status": claim.pc_ClaimStatus,
                "claim_amount": claim.pc_ClaimAmount,
                "claim_paid": claim.pc_ClaimPaid,
                "insurance_type": claim.pc_InsuranceType,
                "received_date": claim.pc_ReceivedDate,
                "statement_begin": claim.pc_StatementBegin,
                "statement_end": claim.pc_StatementEnd,
                "patient_responsibility": claim.pc_PatientResponsibility,
                "prior_auth_num": claim.pc_PriorAuthNum,
                "patient_name": f"{claim.pc_PatientFirst or ''} {claim.pc_PatientLast or ''}".strip(),
                "rendering_id": claim.pc_RenderingID,
                "claim_frequency": claim.pc_ClaimFrequency,
                "service_lines": service_lines_835,
                "carc_codes": claim.carc_codes,
            },
            "original_claim_837": {
                "payer_name": original.ec_PayerName,
                "payer_id": original.ec_PayerID,
                "insurance_type": original.ec_InsuranceType,
                "service_date_from": original.ec_ServiceDateFrom,
                "service_date_to": original.ec_ServiceDateTo,
                "principal_diagnosis": original.ec_PrincipalDiagnosis,
                "additional_diagnoses": [d for d in [
                    original.ec_Diag2, original.ec_Diag3,
                    original.ec_Diag4, original.ec_Diag5
                ] if d],
                "billing_provider_npi": original.ec_BillProvNPI,
                "rendering_provider_npi": original.ec_RendProvNPI,
                "rendering_specialty": original.ec_RendProvSpecialty,
                "prior_authorization": original.ec_PriorAuthorization,
                "place_of_service": original.ec_PlaceOfService,
                "type_of_bill": original.ec_TypeOfBill,
                "claim_frequency": original.ec_ClaimFrequency,
                "delay_reason_code": original.ec_DelayReasonCode,
                "subscriber_id": original.ec_SubscriberID,
                "service_lines": service_lines_837,
            },
        }
