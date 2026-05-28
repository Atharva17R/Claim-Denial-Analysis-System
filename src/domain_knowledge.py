"""
CARC (Claim Adjustment Reason Code) and RARC (Remittance Advice Remark Code)
reference data plus healthcare domain constants.

These are standardised codes used across US healthcare billing.
"""

from typing import Dict, Tuple

# ─────────────────────────────────────────────────────────────
# CARC – Claim Adjustment Reason Codes
# Format: code -> (category, description, recoverability_hint)
# recoverability_hint: "high" | "medium" | "low" | "none"
# ─────────────────────────────────────────────────────────────
CARC_CODES: Dict[str, Tuple[str, str, str]] = {
    "1":   ("Deductible",       "Deductible amount",                                                    "none"),
    "2":   ("Coinsurance",      "Coinsurance amount",                                                   "none"),
    "3":   ("Co-pay",           "Co-payment amount",                                                    "none"),
    "4":   ("Coding",           "Procedure code inconsistent with modifier / modifier missing",          "high"),
    "5":   ("Coding",           "Procedure code inconsistent with bill type",                            "high"),
    "6":   ("Coding",           "Procedure code inconsistent with place of service",                    "high"),
    "7":   ("Coding",           "Procedure code inconsistent with rendering provider specialty",        "medium"),
    "8":   ("COB",              "Claim/service not covered by this payer – coordination of benefits",   "high"),
    "9":   ("Coding",           "Diagnosis code inconsistent with procedure",                           "medium"),
    "10":  ("Coding",           "Diagnosis code inconsistent with patient age",                         "medium"),
    "11":  ("Coding",           "Diagnosis code inconsistent with patient sex",                         "medium"),
    "12":  ("Coding",           "Diagnosis code inconsistent with place of service",                    "medium"),
    "13":  ("Pricing",          "Payment based on contracted / legislative fee",                        "low"),
    "14":  ("Missing Info",     "Payment based on estimated amount",                                    "medium"),
    "15":  ("Coordination",     "Payment adjusted because duplicate claim exists",                      "medium"),
    "16":  ("Missing Info",     "Claim/service lacks information for adjudication",                     "high"),
    "18":  ("Duplicate",        "Exact duplicate claim/service",                                        "medium"),
    "19":  ("Coordination",     "Claim denied – worker's compensation",                                 "medium"),
    "20":  ("Coordination",     "Claim denied – other insurance is primary",                            "high"),
    "21":  ("Coordination",     "Claim denied – no release of information",                             "medium"),
    "22":  ("Coordination",     "Payment based on other party liability",                               "none"),
    "23":  ("Coordination",     "Payment adjusted – payer's COB",                                      "low"),
    "24":  ("Eligibility",      "Charges are covered under a capitation agreement",                     "none"),
    "25":  ("Eligibility",      "Payment denied – not eligible on date of service",                    "medium"),
    "26":  ("Eligibility",      "Expenses incurred prior to eligibility",                               "low"),
    "27":  ("Eligibility",      "Expenses incurred after coverage terminated",                          "low"),
    "29":  ("Timely Filing",    "The time limit for filing has expired",                                "medium"),
    "31":  ("Eligibility",      "Claim denied as patient cannot be identified",                         "high"),
    "32":  ("Eligibility",      "Our records indicate this person is covered elsewhere",                "high"),
    "33":  ("Non-Covered",      "Claim denied – service not covered",                                   "low"),
    "45":  ("Pricing",          "Charge exceeds fee schedule / maximum allowable",                      "none"),
    "49":  ("Non-Covered",      "These are non-covered services for a routine/preventive service",      "low"),
    "50":  ("Medical Necessity","Non-covered – not deemed medically necessary",                          "high"),
    "51":  ("Non-Covered",      "Non-covered – length of stay exceeds DRG",                             "low"),
    "55":  ("Non-Covered",      "Claim denied – procedure/treatment is experimental",                   "low"),
    "58":  ("Missing Info",     "Payment adjusted due to missing/incomplete/invalid other insurance",   "high"),
    "59":  ("Duplicate",        "Processed based on multiple CP",                                       "medium"),
    "60":  ("Non-Covered",      "Charges not covered by this payer",                                    "low"),
    "96":  ("Non-Covered",      "Non-covered charge(s)",                                                "low"),
    "97":  ("Duplicate",        "Payment included in another adjudicated service",                      "medium"),
    "109": ("Network",          "Claim not covered by this payer/contractor",                           "medium"),
    "119": ("Coordination",     "Benefit maximum for this time period has been reached",                "none"),
    "125": ("Missing Info",     "Payment adjusted due to submission/billing error",                     "high"),
    "167": ("Non-Covered",      "Benefit for this service is not included in the plan",                 "low"),
    "170": ("Non-Covered",      "Payment is denied when performed/billed by this type of provider",    "medium"),
    "171": ("Non-Covered",      "Payment denied – service must be performed by the primary surgeon",    "low"),
    "173": ("Auth",             "Service not authorized",                                               "medium"),
    "181": ("Auth",             "Identification number inconsistent in system",                         "high"),
    "182": ("Missing Info",     "Procedure modifier was invalid on the date of service",                "high"),
    "192": ("Pricing",          "Non-standard adjustment code for local use",                           "medium"),
    "197": ("Auth",             "Precertification/authorization/notification absent",                   "high"),
    "200": ("Duplicate",        "Expenses incurred during lapse in coverage",                           "medium"),
    "237": ("Non-Covered",      "Legislated/regulatory penalty",                                       "none"),
    "242": ("Missing Info",     "Services not provided by network/primary care providers",              "medium"),
    "252": ("Missing Info",     "Attachment/other documentation required",                              "high"),
    "253": ("Missing Info",     "Sequestration – reduction in federal payment",                        "none"),
    "272": ("Coding",           "Coverage/program guidelines were not met",                             "medium"),
}

# ─────────────────────────────────────────────────────────────
# RARC – Remittance Advice Remark Codes (selected common ones)
# ─────────────────────────────────────────────────────────────
RARC_CODES: Dict[str, str] = {
    "N1":   "Alert: You may appeal this decision",
    "N2":   "This allowance has been made in accordance with the most appropriate level of care provisions of the plan",
    "N20":  "Missing/incomplete/invalid HCPCS modifier(s)",
    "N30":  "Patient not found in this plan",
    "N95":  "This claim/service is not payable under our claims/fee schedule; however, payment has been made",
    "N115": "This decision was based on clinical guidelines",
    "N130": "Consult your provider manual for additional information on this service",
    "N180": "This service was performed in an unauthorized facility",
    "N245": "Claim not found",
    "N386": "This decision was based on clinical guidelines for medical necessity",
    "N432": "Adjustment based on a Recovery Audit",
    "M20":  "Missing/incomplete/invalid HCPCS modifier(s)",
    "M27":  "Alert: The patient is not liable for payment for this service",
    "MA01": "If you do not agree with what we approved for these services, you may appeal our decision",
    "MA04": "Secondary payment cannot be considered without the identity of or payment information from the primary payer",
    "MA130":"Your claim contains incomplete and/or invalid information, and no appeal rights are afforded",
    "MA15": "Separately billed services/tests have been bundled as they are considered components of the same procedure",
    "MA18": "The claim information is also being forwarded to the patient's supplemental insurer",
    "MA30": "Missing/incomplete/invalid type of bill",
}

# ─────────────────────────────────────────────────────────────
# Timely filing windows by insurance type (days from service date)
# ─────────────────────────────────────────────────────────────
TIMELY_FILING_LIMITS: Dict[str, int] = {
    "Medicare":    365,
    "Medicaid":    365,   # varies by state; 365 is the federal minimum
    "Commercial":  180,   # typical; ranges 90–365 depending on payer
    "Tricare":     365,
    "Workers Comp": 365,
}

# Known payer-specific timely filing overrides (payer_id -> days)
PAYER_FILING_LIMITS: Dict[str, int] = {
    "BCBS-IL":  365,
    "BCBS-TX":  365,
    "UHC":      180,
    "AETNA":    180,
    "CIGNA":    180,
    "HUMANA":   365,
}

# ─────────────────────────────────────────────────────────────
# Procedure codes requiring prior authorisation (selected)
# ─────────────────────────────────────────────────────────────
AUTH_REQUIRED_PROCEDURES = {
    "27447",  # Total knee arthroplasty
    "27130",  # Total hip arthroplasty
    "22612",  # Lumbar fusion
    "72148",  # MRI lumbar spine without contrast
    "72141",  # MRI cervical spine without contrast
    "70553",  # MRI brain with contrast
    "43239",  # EGD with biopsy
    "45378",  # Colonoscopy
    "33533",  # CABG arterial
    "93306",  # Echocardiogram
    "27824",  # ORIF distal tibia
}

# ICD-10 diagnosis codes commonly challenged for medical necessity
HIGH_DENIAL_DIAGNOSES = {
    "M54.5",   # Low back pain – often denied for advanced imaging
    "M54.2",   # Cervicalgia – similarly challenged
    "F41.9",   # Anxiety disorder – mental health scrutiny
    "F32.9",   # Major depressive disorder
    "G89.29",  # Chronic pain syndrome
}

# Procedure-diagnosis pairs frequently triggering medical necessity denials
MEDICAL_NECESSITY_RISK_PAIRS = {
    ("72148", "M54.5"),   # MRI lumbar for low back pain without red flags
    ("72141", "M54.2"),   # MRI cervical for neck pain
    ("70553", "G43.909"), # Brain MRI for migraine without neurological deficit
}

# Modifiers that affect bundling / reimbursement
SIGNIFICANT_MODIFIERS = {
    "25": "Significant, separately identifiable E&M service",
    "26": "Professional component",
    "59": "Distinct procedural service (unbundling)",
    "TC": "Technical component",
    "GT": "Via interactive audio and video telecommunications (telehealth)",
    "95": "Synchronous telemedicine service",
    "QW": "CLIA-waived test",
    "GY": "Item/service statutorily excluded",
    "GA": "Waiver of liability statement on file",
    "GZ": "Item expected to be denied as not medically necessary",
    "LT": "Left side",
    "RT": "Right side",
    "50": "Bilateral procedure",
    "51": "Multiple procedures",
    "52": "Reduced services",
    "53": "Discontinued procedure",
    "76": "Repeat procedure by same physician",
    "77": "Repeat procedure by different physician",
    "79": "Unrelated procedure/service by same physician during post-op period",
    "80": "Assistant surgeon",
    "AS": "Physician assistant/nurse practitioner as assistant at surgery",
}

# Place of service codes
PLACE_OF_SERVICE = {
    "11": "Office",
    "12": "Home",
    "21": "Inpatient Hospital",
    "22": "Outpatient Hospital",
    "23": "Emergency Room",
    "24": "Ambulatory Surgical Center",
    "31": "Skilled Nursing Facility",
    "32": "Nursing Facility",
    "41": "Ambulance – Land",
    "51": "Inpatient Psychiatric Facility",
    "71": "State/Local Public Health Clinic",
    "72": "Rural Health Clinic",
    "81": "Independent Laboratory",
}

# Delay reason codes (ec_DelayReasonCode)
DELAY_REASON_CODES: Dict[str, str] = {
    "1":  "Proof of eligibility unknown or unavailable",
    "2":  "Litigation",
    "3":  "Authorization delays",
    "4":  "Delay in certifying provider",
    "5":  "Delay in supplying billing forms",
    "6":  "Delay in delivery of custom-made appliances",
    "7":  "Third-party processing delay",
    "8":  "Delay in eligibility determination",
    "9":  "Original claim rejected or denied",
    "10": "Administration delay in prior authorization",
    "11": "Other",
    "15": "Natural disaster",
}

# Claim frequency codes
CLAIM_FREQUENCY_CODES: Dict[str, str] = {
    "1": "Original claim",
    "2": "Interim – First Claim",
    "3": "Interim – Continuing Claim",
    "4": "Interim – Last Claim",
    "5": "Late Charge",
    "7": "Replacement of prior claim",
    "8": "Void/Cancel of prior claim",
    "9": "Final claim for a Home Health PPS episode",
}
