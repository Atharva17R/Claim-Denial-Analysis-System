"""
Synthetic claim data generator.
Uses Claude to generate realistic claims + includes hand-crafted edge cases.
"""

from __future__ import annotations
import json
import logging
import random
from datetime import date, timedelta
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Hand-crafted synthetic claims – realistic edge cases
# These complement the LLM-generated batch.
# ─────────────────────────────────────────────────────────────

SAMPLE_CLAIMS_FROM_ASSIGNMENT = [
    # Claim A – Timely Filing (CARC 29, Commercial, 278 days late)
    {
        "claim_835": {
            "pc_ClaimID": "CLM-2026-00142",
            "pc_ClaimStatus": "4",
            "pc_ClaimAmount": 4500.00,
            "pc_ClaimPaid": 0.00,
            "pc_InsuranceType": "Commercial",
            "pc_ReceivedDate": "2026-03-20",
            "pc_StatementBegin": "2025-06-15",
            "pc_StatementEnd": "2025-06-15",
            "pc_PatientLast": "Johnson",
            "pc_PatientFirst": "Maria",
            "service_lines": [{
                "pcl_ProcedureCode": "99214",
                "pcl_ChargedAmount": 4500.00,
                "pcl_PaidAmount": 0.00,
                "pcl_AllowedAmount": None,
                "pcl_ProcedureModifier1": None,
                "pcl_RemarkCodes": "MA130",
                "adjustments": [{
                    "pcla_AdjustmentGroup": "CO",
                    "pcla_AdjustmentReason": "29",
                    "pcla_AdjustmentAmount": 4500.00
                }]
            }]
        },
        "claim_837": {
            "ec_ClaimNo": "CLM-2026-00142",
            "ec_Amount": 4500.00,
            "ec_PayerName": "Blue Cross Blue Shield",
            "ec_PayerID": "BCBS-IL",
            "ec_InsuranceType": "Commercial",
            "ec_ServiceDateFrom": "2025-06-15",
            "ec_ServiceDateTo": "2025-06-15",
            "ec_PrincipalDiagnosis": "J06.9",
            "ec_BillProvNPI": "1234567890",
            "ec_DelayReasonCode": "",
            "ec_ClaimFrequency": "1",
            "ec_SubscriberID": "XYZ123456",
            "ec_PlaceOfService": "11",
            "service_lines": [{
                "cd_ProcedureCode": "99214",
                "cd_Amount": 4500.00,
                "cd_Quantity": 1,
                "cd_Modifier1": None,
                "cd_PlaceOfService": "11",
                "cd_ServiceDateFrom": "2025-06-15",
                "cd_DiagPointer1": "1"
            }]
        }
    },
    # Claim B – Missing Information (CARC 16, Medicare, N20 remark = missing modifier)
    {
        "claim_835": {
            "pc_ClaimID": "CLM-2026-00287",
            "pc_ClaimStatus": "4",
            "pc_ClaimAmount": 12800.00,
            "pc_ClaimPaid": 0.00,
            "pc_InsuranceType": "Medicare",
            "pc_ReceivedDate": "2026-02-10",
            "pc_StatementBegin": "2026-01-08",
            "pc_StatementEnd": "2026-01-08",
            "pc_PatientLast": "Thompson",
            "pc_PatientFirst": "Robert",
            "service_lines": [{
                "pcl_ProcedureCode": "27447",
                "pcl_ChargedAmount": 12800.00,
                "pcl_PaidAmount": 0.00,
                "pcl_AllowedAmount": None,
                "pcl_ProcedureModifier1": "",
                "pcl_RemarkCodes": "N20",
                "adjustments": [{
                    "pcla_AdjustmentGroup": "CO",
                    "pcla_AdjustmentReason": "16",
                    "pcla_AdjustmentAmount": 12800.00
                }]
            }]
        },
        "claim_837": {
            "ec_ClaimNo": "CLM-2026-00287",
            "ec_Amount": 12800.00,
            "ec_PayerName": "Medicare Part B",
            "ec_PayerID": "MEDICARE",
            "ec_InsuranceType": "Medicare",
            "ec_ServiceDateFrom": "2026-01-08",
            "ec_ServiceDateTo": "2026-01-08",
            "ec_PrincipalDiagnosis": "M17.11",
            "ec_PriorAuthorization": "AUTH-998877",
            "ec_BillProvNPI": "9876543210",
            "ec_TypeOfBill": "131",
            "ec_ClaimFrequency": "1",
            "ec_PlaceOfService": "21",
            "service_lines": [{
                "cd_ProcedureCode": "27447",
                "cd_Amount": 12800.00,
                "cd_Quantity": 1,
                "cd_Modifier1": None,
                "cd_PlaceOfService": "21",
                "cd_ServiceDateFrom": "2026-01-08",
                "cd_DiagPointer1": "1"
            }]
        }
    },
    # Claim C – Medical Necessity (CARC 50, MRI lumbar for low back pain, no prior auth)
    {
        "claim_835": {
            "pc_ClaimID": "CLM-2026-00391",
            "pc_ClaimStatus": "4",
            "pc_ClaimAmount": 8200.00,
            "pc_ClaimPaid": 0.00,
            "pc_InsuranceType": "Commercial",
            "pc_ReceivedDate": "2026-03-05",
            "pc_StatementBegin": "2026-02-20",
            "pc_StatementEnd": "2026-02-20",
            "pc_PatientLast": "Williams",
            "pc_PatientFirst": "Sandra",
            "service_lines": [{
                "pcl_ProcedureCode": "72148",
                "pcl_ChargedAmount": 8200.00,
                "pcl_PaidAmount": 0.00,
                "pcl_AllowedAmount": None,
                "pcl_ProcedureModifier1": None,
                "pcl_RemarkCodes": "N386",
                "adjustments": [{
                    "pcla_AdjustmentGroup": "CO",
                    "pcla_AdjustmentReason": "50",
                    "pcla_AdjustmentAmount": 8200.00
                }]
            }]
        },
        "claim_837": {
            "ec_ClaimNo": "CLM-2026-00391",
            "ec_Amount": 8200.00,
            "ec_PayerName": "Aetna",
            "ec_PayerID": "AETNA",
            "ec_InsuranceType": "Commercial",
            "ec_ServiceDateFrom": "2026-02-20",
            "ec_ServiceDateTo": "2026-02-20",
            "ec_PrincipalDiagnosis": "M54.5",
            "ec_Diag2": "M51.16",
            "ec_PriorAuthorization": "",
            "ec_BillProvNPI": "5678901234",
            "ec_RendProvNPI": "5678901234",
            "ec_RendProvSpecialty": "Radiology",
            "ec_PlaceOfService": "22",
            "ec_ClaimFrequency": "1",
            "service_lines": [{
                "cd_ProcedureCode": "72148",
                "cd_Amount": 8200.00,
                "cd_Quantity": 1,
                "cd_Modifier1": None,
                "cd_PlaceOfService": "22",
                "cd_ServiceDateFrom": "2026-02-20",
                "cd_DiagPointer1": "1"
            }]
        }
    },
    # Claim D – Duplicate (CARC 18, but frequency=1 not 7 suggesting true original)
    {
        "claim_835": {
            "pc_ClaimID": "CLM-2026-00455",
            "pc_ClaimStatus": "4",
            "pc_ClaimAmount": 3200.00,
            "pc_ClaimPaid": 0.00,
            "pc_InsuranceType": "Commercial",
            "pc_ReceivedDate": "2026-02-28",
            "pc_StatementBegin": "2026-01-10",
            "pc_StatementEnd": "2026-01-10",
            "pc_PatientLast": "Davis",
            "pc_PatientFirst": "Michael",
            "service_lines": [{
                "pcl_ProcedureCode": "99213",
                "pcl_ChargedAmount": 3200.00,
                "pcl_PaidAmount": 0.00,
                "pcl_AllowedAmount": None,
                "pcl_ProcedureModifier1": None,
                "pcl_RemarkCodes": None,
                "adjustments": [{
                    "pcla_AdjustmentGroup": "CO",
                    "pcla_AdjustmentReason": "18",
                    "pcla_AdjustmentAmount": 3200.00
                }]
            }]
        },
        "claim_837": {
            "ec_ClaimNo": "CLM-2026-00455",
            "ec_Amount": 3200.00,
            "ec_PayerName": "United Healthcare",
            "ec_PayerID": "UHC",
            "ec_InsuranceType": "Commercial",
            "ec_ServiceDateFrom": "2026-01-10",
            "ec_ServiceDateTo": "2026-01-10",
            "ec_PrincipalDiagnosis": "J20.9",
            "ec_BillProvNPI": "1234567890",
            "ec_ClaimFrequency": "1",
            "ec_PlaceOfService": "11",
            "service_lines": [{
                "cd_ProcedureCode": "99213",
                "cd_Amount": 3200.00,
                "cd_Quantity": 1,
                "cd_PlaceOfService": "11",
                "cd_ServiceDateFrom": "2026-01-10",
                "cd_DiagPointer1": "1"
            }]
        }
    },
]

# ─────────────────────────────────────────────────────────────
# Additional hand-crafted edge cases
# ─────────────────────────────────────────────────────────────

EDGE_CASE_CLAIMS = [
    # Edge 1: Auth was present in 837 but still denied for CARC 197 (payer error)
    {
        "claim_835": {
            "pc_ClaimID": "CLM-2026-00512",
            "pc_ClaimStatus": "4",
            "pc_ClaimAmount": 32500.00,
            "pc_ClaimPaid": 0.00,
            "pc_InsuranceType": "Commercial",
            "pc_ReceivedDate": "2026-02-15",
            "pc_StatementBegin": "2026-02-03",
            "pc_StatementEnd": "2026-02-03",
            "pc_PatientLast": "Garcia",
            "pc_PatientFirst": "Elena",
            "pc_PriorAuthNum": "PA-20260103-778",
            "service_lines": [{
                "pcl_ProcedureCode": "27130",
                "pcl_ChargedAmount": 32500.00,
                "pcl_PaidAmount": 0.00,
                "pcl_RemarkCodes": "N1",
                "adjustments": [{
                    "pcla_AdjustmentGroup": "CO",
                    "pcla_AdjustmentReason": "197",
                    "pcla_AdjustmentAmount": 32500.00
                }]
            }]
        },
        "claim_837": {
            "ec_ClaimNo": "CLM-2026-00512",
            "ec_Amount": 32500.00,
            "ec_PayerName": "Cigna",
            "ec_PayerID": "CIGNA",
            "ec_InsuranceType": "Commercial",
            "ec_ServiceDateFrom": "2026-02-03",
            "ec_ServiceDateTo": "2026-02-03",
            "ec_PrincipalDiagnosis": "M16.11",
            "ec_PriorAuthorization": "PA-20260103-778",   # auth IS present
            "ec_BillProvNPI": "3456789012",
            "ec_RendProvSpecialty": "Orthopedic Surgery",
            "ec_PlaceOfService": "21",
            "ec_ClaimFrequency": "1",
            "service_lines": [{
                "cd_ProcedureCode": "27130",
                "cd_Amount": 32500.00,
                "cd_Quantity": 1,
                "cd_PlaceOfService": "21",
                "cd_ServiceDateFrom": "2026-02-03",
                "cd_PriorAuthNo": "PA-20260103-778",
                "cd_DiagPointer1": "1"
            }]
        }
    },
    # Edge 2: Timely filing WITH a valid delay reason code (recoverable)
    {
        "claim_835": {
            "pc_ClaimID": "CLM-2026-00603",
            "pc_ClaimStatus": "4",
            "pc_ClaimAmount": 7800.00,
            "pc_ClaimPaid": 0.00,
            "pc_InsuranceType": "Medicare",
            "pc_ReceivedDate": "2026-03-10",
            "pc_StatementBegin": "2025-05-01",
            "pc_StatementEnd": "2025-05-01",
            "pc_PatientLast": "Brown",
            "pc_PatientFirst": "James",
            "service_lines": [{
                "pcl_ProcedureCode": "93306",
                "pcl_ChargedAmount": 7800.00,
                "pcl_PaidAmount": 0.00,
                "pcl_RemarkCodes": "MA130",
                "adjustments": [{
                    "pcla_AdjustmentGroup": "CO",
                    "pcla_AdjustmentReason": "29",
                    "pcla_AdjustmentAmount": 7800.00
                }]
            }]
        },
        "claim_837": {
            "ec_ClaimNo": "CLM-2026-00603",
            "ec_Amount": 7800.00,
            "ec_PayerName": "Medicare Part B",
            "ec_PayerID": "MEDICARE",
            "ec_InsuranceType": "Medicare",
            "ec_ServiceDateFrom": "2025-05-01",
            "ec_PrincipalDiagnosis": "I51.9",
            "ec_BillProvNPI": "7890123456",
            "ec_DelayReasonCode": "2",   # Litigation – valid delay reason
            "ec_ClaimFrequency": "1",
            "ec_PlaceOfService": "22",
            "service_lines": [{
                "cd_ProcedureCode": "93306",
                "cd_Amount": 7800.00,
                "cd_Quantity": 1,
                "cd_PlaceOfService": "22",
                "cd_ServiceDateFrom": "2025-05-01",
                "cd_DiagPointer1": "1"
            }]
        }
    },
    # Edge 3: Replacement claim (freq=7) denied as duplicate – should NOT be denied
    {
        "claim_835": {
            "pc_ClaimID": "CLM-2026-00721",
            "pc_ClaimStatus": "4",
            "pc_ClaimAmount": 5600.00,
            "pc_ClaimPaid": 0.00,
            "pc_InsuranceType": "Medicaid",
            "pc_ReceivedDate": "2026-03-01",
            "pc_StatementBegin": "2026-01-20",
            "pc_StatementEnd": "2026-01-20",
            "pc_PatientLast": "Martinez",
            "pc_PatientFirst": "Ana",
            "service_lines": [{
                "pcl_ProcedureCode": "45378",
                "pcl_ChargedAmount": 5600.00,
                "pcl_PaidAmount": 0.00,
                "pcl_RemarkCodes": None,
                "adjustments": [{
                    "pcla_AdjustmentGroup": "CO",
                    "pcla_AdjustmentReason": "97",
                    "pcla_AdjustmentAmount": 5600.00
                }]
            }]
        },
        "claim_837": {
            "ec_ClaimNo": "CLM-2026-00721",
            "ec_Amount": 5600.00,
            "ec_PayerName": "Medicaid",
            "ec_PayerID": "MEDICAID-IL",
            "ec_InsuranceType": "Medicaid",
            "ec_ServiceDateFrom": "2026-01-20",
            "ec_PrincipalDiagnosis": "K92.1",
            "ec_Diag2": "Z12.11",
            "ec_BillProvNPI": "2345678901",
            "ec_ClaimFrequency": "7",   # Replacement – NOT a duplicate
            "ec_PlaceOfService": "22",
            "service_lines": [{
                "cd_ProcedureCode": "45378",
                "cd_Amount": 5600.00,
                "cd_Quantity": 1,
                "cd_PlaceOfService": "22",
                "cd_ServiceDateFrom": "2026-01-20",
                "cd_DiagPointer1": "1"
            }]
        }
    },
    # Edge 4: Paid claim (control – not denied)
    {
        "claim_835": {
            "pc_ClaimID": "CLM-2026-00820",
            "pc_ClaimStatus": "1",
            "pc_ClaimAmount": 3500.00,
            "pc_ClaimPaid": 2800.00,
            "pc_InsuranceType": "Commercial",
            "pc_ReceivedDate": "2026-01-15",
            "pc_StatementBegin": "2026-01-05",
            "pc_StatementEnd": "2026-01-05",
            "pc_PatientLast": "Lee",
            "pc_PatientFirst": "Jennifer",
            "service_lines": [{
                "pcl_ProcedureCode": "99213",
                "pcl_ChargedAmount": 3500.00,
                "pcl_PaidAmount": 2800.00,
                "pcl_AllowedAmount": 2800.00,
                "pcl_ProcedureModifier1": "25",
                "pcl_RemarkCodes": None,
                "adjustments": [{
                    "pcla_AdjustmentGroup": "CO",
                    "pcla_AdjustmentReason": "45",
                    "pcla_AdjustmentAmount": 700.00
                }]
            }]
        },
        "claim_837": {
            "ec_ClaimNo": "CLM-2026-00820",
            "ec_Amount": 3500.00,
            "ec_PayerName": "United Healthcare",
            "ec_PayerID": "UHC",
            "ec_InsuranceType": "Commercial",
            "ec_ServiceDateFrom": "2026-01-05",
            "ec_PrincipalDiagnosis": "J20.9",
            "ec_BillProvNPI": "1234567890",
            "ec_ClaimFrequency": "1",
            "ec_PlaceOfService": "11",
            "service_lines": [{
                "cd_ProcedureCode": "99213",
                "cd_Amount": 3500.00,
                "cd_Quantity": 1,
                "cd_Modifier1": "25",
                "cd_PlaceOfService": "11",
                "cd_ServiceDateFrom": "2026-01-05",
                "cd_DiagPointer1": "1"
            }]
        }
    },
]


def generate_programmatic_claims(n: int = 20) -> List[Dict]:
    """
    Generate additional synthetic claims programmatically (no API call).
    These cover a range of scenarios deterministically.
    """
    random.seed(42)
    claims = []

    payers = [
        ("Blue Cross Blue Shield", "BCBS-TX", "Commercial"),
        ("Aetna", "AETNA", "Commercial"),
        ("United Healthcare", "UHC", "Commercial"),
        ("Cigna", "CIGNA", "Commercial"),
        ("Humana", "HUMANA", "Commercial"),
        ("Medicare Part B", "MEDICARE", "Medicare"),
        ("Medicaid", "MEDICAID-TX", "Medicaid"),
    ]
    procedures = [
        ("99213", 350, "11"),   # office visit low
        ("99214", 550, "11"),   # office visit medium
        ("99215", 750, "11"),   # office visit high
        ("72148", 2200, "22"),  # MRI lumbar
        ("27447", 28000, "21"), # total knee
        ("27130", 30000, "21"), # total hip
        ("43239", 4200, "24"),  # EGD
        ("93306", 3800, "22"),  # echo
        ("45378", 5500, "24"),  # colonoscopy
        ("22612", 42000, "21"), # lumbar fusion
    ]
    diagnoses = [
        "M54.5", "M17.11", "M16.11", "J06.9", "J20.9",
        "K92.1", "I51.9", "M51.16", "Z12.11", "F41.9",
    ]
    denial_scenarios = [
        ("4", "CO", None, "4"),          # coding error
        ("16", "CO", "N20", "4"),        # missing modifier
        ("16", "CO", "N245", "4"),       # missing info
        ("18", "CO", None, "4"),         # duplicate
        ("29", "CO", "MA130", "4"),      # timely filing
        ("50", "CO", "N386", "4"),       # medical necessity
        ("97", "CO", None, "4"),         # bundled
        ("197", "CO", "N1", "4"),        # no auth
        ("252", "CO", None, "4"),        # missing attachment
        (None, "CO", None, "1"),         # paid
    ]

    base_year = 2025
    for i in range(n):
        idx = i % len(payers)
        payer_name, payer_id, ins_type = payers[idx]
        proc_code, base_charge, pos = procedures[i % len(procedures)]
        diag = diagnoses[i % len(diagnoses)]
        scenario = denial_scenarios[i % len(denial_scenarios)]
        carc, group, rarc, status = scenario

        svc_date = date(base_year, 1, 1) + timedelta(days=random.randint(0, 350))
        # For timely filing denials, make received date very late
        if carc == "29":
            received_date = svc_date + timedelta(days=random.randint(200, 400))
        else:
            received_date = svc_date + timedelta(days=random.randint(7, 60))

        charge = round(base_charge * random.uniform(0.9, 1.1), 2)
        paid = round(charge * 0.75, 2) if status == "1" else 0.0
        has_auth = proc_code in {"27447", "27130", "22612", "72148", "93306", "45378"}
        auth_num = f"AUTH-{svc_date.year}{svc_date.month:02d}-{random.randint(1000,9999)}" if has_auth else None

        # For CARC 197, sometimes include auth anyway (payer error edge case)
        if carc == "197" and random.random() < 0.4:
            auth_num = f"AUTH-{svc_date.year}{svc_date.month:02d}-{random.randint(1000,9999)}"

        claim_id = f"CLM-{svc_date.year}-{10000 + i}"
        npi = f"{random.randint(1000000000, 9999999999)}"
        subscriber_id = f"MBR{random.randint(100000, 999999)}"

        adjustments = []
        if carc:
            adjustments.append({
                "pcla_AdjustmentGroup": group,
                "pcla_AdjustmentReason": carc,
                "pcla_AdjustmentAmount": charge,
            })
        else:
            adjustments.append({
                "pcla_AdjustmentGroup": "CO",
                "pcla_AdjustmentReason": "45",
                "pcla_AdjustmentAmount": charge - paid,
            })

        claims.append({
            "claim_835": {
                "pc_ClaimID": claim_id,
                "pc_ClaimStatus": status,
                "pc_ClaimAmount": charge,
                "pc_ClaimPaid": paid,
                "pc_InsuranceType": ins_type,
                "pc_ReceivedDate": received_date.isoformat(),
                "pc_StatementBegin": svc_date.isoformat(),
                "pc_StatementEnd": svc_date.isoformat(),
                "pc_PatientLast": f"Patient{i}",
                "pc_PatientFirst": f"Test",
                "pc_PriorAuthNum": auth_num if status == "1" else None,
                "service_lines": [{
                    "pcl_ProcedureCode": proc_code,
                    "pcl_ChargedAmount": charge,
                    "pcl_PaidAmount": paid,
                    "pcl_AllowedAmount": paid if paid > 0 else None,
                    "pcl_ProcedureModifier1": None,
                    "pcl_RemarkCodes": rarc,
                    "adjustments": adjustments,
                }]
            },
            "claim_837": {
                "ec_ClaimNo": claim_id,
                "ec_Amount": charge,
                "ec_PayerName": payer_name,
                "ec_PayerID": payer_id,
                "ec_InsuranceType": ins_type,
                "ec_ServiceDateFrom": svc_date.isoformat(),
                "ec_ServiceDateTo": svc_date.isoformat(),
                "ec_PrincipalDiagnosis": diag,
                "ec_BillProvNPI": npi,
                "ec_PriorAuthorization": auth_num,
                "ec_PlaceOfService": pos,
                "ec_ClaimFrequency": "1",
                "ec_DelayReasonCode": None,
                "ec_SubscriberID": subscriber_id,
                "service_lines": [{
                    "cd_ProcedureCode": proc_code,
                    "cd_Amount": charge,
                    "cd_Quantity": 1,
                    "cd_PlaceOfService": pos,
                    "cd_ServiceDateFrom": svc_date.isoformat(),
                    "cd_DiagPointer1": "1",
                    "cd_PriorAuthNo": auth_num,
                }]
            }
        })

    return claims


def generate_extra_paid_claims(n: int = 12) -> List[Dict]:
    """Generate additional paid claims to balance the dataset."""
    import random
    random.seed(99)
    payers = [
        ("Blue Cross Blue Shield", "BCBS-TX", "Commercial"),
        ("Aetna", "AETNA", "Commercial"),
        ("United Healthcare", "UHC", "Commercial"),
        ("Medicare Part B", "MEDICARE", "Medicare"),
    ]
    procedures = [("99213", 350, "11"), ("99214", 550, "11"), ("72148", 2200, "22"),
                  ("27447", 28000, "21"), ("93306", 3800, "22")]
    diagnoses = ["M54.5", "M17.11", "J06.9", "J20.9", "I51.9"]
    claims = []
    from datetime import date, timedelta
    for i in range(n):
        payer_name, payer_id, ins_type = payers[i % len(payers)]
        proc, base_charge, pos = procedures[i % len(procedures)]
        diag = diagnoses[i % len(diagnoses)]
        charge = round(base_charge * random.uniform(0.9, 1.1), 2)
        paid = round(charge * random.uniform(0.65, 0.85), 2)
        svc = date(2025, 1, 1) + timedelta(days=random.randint(0, 300))
        recv = svc + timedelta(days=random.randint(7, 45))
        cid = f"CLM-PAID-{5000+i}"
        npi = f"{random.randint(1000000000, 9999999999)}"
        claims.append({
            "claim_835": {
                "pc_ClaimID": cid, "pc_ClaimStatus": "1",
                "pc_ClaimAmount": charge, "pc_ClaimPaid": paid,
                "pc_InsuranceType": ins_type,
                "pc_ReceivedDate": recv.isoformat(),
                "pc_StatementBegin": svc.isoformat(),
                "pc_StatementEnd": svc.isoformat(),
                "pc_PatientLast": f"PaidPt{i}", "pc_PatientFirst": "Test",
                "service_lines": [{
                    "pcl_ProcedureCode": proc, "pcl_ChargedAmount": charge,
                    "pcl_PaidAmount": paid, "pcl_AllowedAmount": paid,
                    "adjustments": [{"pcla_AdjustmentGroup": "CO",
                                      "pcla_AdjustmentReason": "45",
                                      "pcla_AdjustmentAmount": charge - paid}]
                }]
            },
            "claim_837": {
                "ec_ClaimNo": cid, "ec_Amount": charge,
                "ec_PayerName": payer_name, "ec_PayerID": payer_id,
                "ec_InsuranceType": ins_type,
                "ec_ServiceDateFrom": svc.isoformat(),
                "ec_ServiceDateTo": svc.isoformat(),
                "ec_PrincipalDiagnosis": diag, "ec_BillProvNPI": npi,
                "ec_ClaimFrequency": "1", "ec_PlaceOfService": pos,
                "service_lines": [{
                    "cd_ProcedureCode": proc, "cd_Amount": charge,
                    "cd_Quantity": 1, "cd_PlaceOfService": pos,
                    "cd_ServiceDateFrom": svc.isoformat(), "cd_DiagPointer1": "1"
                }]
            }
        })
    return claims


def get_full_synthetic_dataset() -> List[Dict]:
    """Return the complete synthetic dataset (assignment + edge cases + programmatic)."""
    return (
        SAMPLE_CLAIMS_FROM_ASSIGNMENT
        + EDGE_CASE_CLAIMS
        + generate_programmatic_claims(22)
        + generate_extra_paid_claims(12)
    )


def save_synthetic_dataset(path: str) -> None:
    """Save the full synthetic dataset to a JSON file."""
    data = get_full_synthetic_dataset()
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    logger.info("Saved %d synthetic claims to %s", len(data), path)


if __name__ == "__main__":
    import os
    os.makedirs("data/synthetic", exist_ok=True)
    save_synthetic_dataset("data/synthetic/claims_dataset.json")
    print(f"Generated {len(get_full_synthetic_dataset())} claims")
