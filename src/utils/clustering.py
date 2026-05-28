"""
Denial clustering engine for Problem 3 – Batch Intelligence.

Groups denied claims into actionable clusters using a combination of
rules-based grouping and LLM-powered summarisation.
"""

from __future__ import annotations
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.models import JoinedClaim
from src.domain_knowledge import CARC_CODES
from src.utils.similarity import _normalise_payer, _get_procedure_codes

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Base recovery rate assumptions by CARC category
# Informed by industry benchmarks (HFMA, MGMA studies)
# ─────────────────────────────────────────────
CARC_RECOVERY_RATES: Dict[str, float] = {
    "16":  0.80,   # Missing info – supply it and resubmit
    "252": 0.80,   # Missing attachment – supply and resubmit
    "197": 0.68,   # No prior auth – retro auth possible; high success if auth obtained
    "4":   0.72,   # Coding error – modifier fix often recoverable
    "5":   0.65,   # Bill type inconsistency
    "6":   0.65,   # Place of service mismatch
    "50":  0.52,   # Medical necessity – requires clinical docs
    "29":  0.32,   # Timely filing – hardest to overturn; depends on delay reason
    "18":  0.62,   # Duplicate – often recoverable if not true duplicate
    "97":  0.55,   # Bundled – requires unbundling justification
    "96":  0.12,   # Non-covered – rarely recoverable
    "25":  0.35,   # Eligibility – moderate if patient was eligible
    "27":  0.20,   # Post-termination – low
    "20":  0.60,   # COB – high if COB properly documented
    "58":  0.70,   # Missing other insurance info
}

DEFAULT_RECOVERY_RATE = 0.40  # fallback for unknown CARC


@dataclass
class ClusterKey:
    """Defines what makes two denials belong to the same cluster."""
    carc_code: str
    payer: str       # normalised payer name
    insurance_type: str

    def __hash__(self):
        return hash((self.carc_code, self.payer, self.insurance_type))

    def __eq__(self, other):
        return (
            self.carc_code == other.carc_code
            and self.payer == other.payer
            and self.insurance_type == other.insurance_type
        )

    def display_name(self) -> str:
        carc_info = CARC_CODES.get(self.carc_code, ("Unknown", "Unknown reason", "low"))
        category = carc_info[0]
        return f"{self.payer.title()} – CARC {self.carc_code} ({category})"


@dataclass
class DenialCluster:
    key: ClusterKey
    claims: List[JoinedClaim] = field(default_factory=list)

    @property
    def total_denied_amount(self) -> float:
        return sum(c.claim_835.pc_ClaimAmount for c in self.claims)

    @property
    def claim_count(self) -> int:
        return len(self.claims)

    @property
    def recovery_rate(self) -> float:
        return CARC_RECOVERY_RATES.get(self.key.carc_code, DEFAULT_RECOVERY_RATE)

    @property
    def estimated_recoverable(self) -> float:
        return round(self.total_denied_amount * self.recovery_rate, 2)

    @property
    def priority(self) -> str:
        amt = self.estimated_recoverable
        if amt >= 50_000:
            return "critical"
        elif amt >= 20_000:
            return "high"
        elif amt >= 5_000:
            return "medium"
        return "low"

    @property
    def procedure_codes(self) -> List[str]:
        codes = set()
        for c in self.claims:
            codes |= _get_procedure_codes(c)
        return sorted(codes)

    def to_dict(self) -> Dict:
        carc_info = CARC_CODES.get(self.key.carc_code, ("Unknown", "Unknown CARC", "low"))
        return {
            "cluster_id": f"{self.key.payer}_{self.key.carc_code}_{self.key.insurance_type}",
            "cluster_name": self.key.display_name(),
            "primary_denial_reason": f"CARC {self.key.carc_code}: {carc_info[1]}",
            "carc_category": carc_info[0],
            "payer": self.key.payer,
            "insurance_type": self.key.insurance_type,
            "procedure_codes": self.procedure_codes,
            "claim_count": self.claim_count,
            "claim_ids": [c.claim_id for c in self.claims],
            "total_denied_amount": round(self.total_denied_amount, 2),
            "estimated_recovery_rate": self.recovery_rate,
            "estimated_recoverable_amount": self.estimated_recoverable,
            "priority": self.priority,
        }


def cluster_denied_claims(
    claims: List[JoinedClaim],
) -> List[DenialCluster]:
    """
    Cluster denied claims by (primary CARC code, payer, insurance type).
    Returns clusters sorted by estimated recoverable amount descending.
    """
    denied = [c for c in claims if c.claim_835.is_denied]
    cluster_map: Dict[ClusterKey, DenialCluster] = defaultdict(
        lambda: DenialCluster(key=ClusterKey("", "", ""))
    )

    for claim in denied:
        carc_codes = claim.claim_835.carc_codes
        # Use the primary (highest-amount) CARC code
        primary_carc = carc_codes[0] if carc_codes else "UNKNOWN"
        key = ClusterKey(
            carc_code=primary_carc,
            payer=_normalise_payer(claim.payer_name),
            insurance_type=claim.insurance_type,
        )
        if key not in cluster_map:
            cluster_map[key] = DenialCluster(key=key)
        cluster_map[key].claims.append(claim)

    clusters = list(cluster_map.values())
    clusters.sort(key=lambda cl: cl.estimated_recoverable, reverse=True)
    return clusters


def build_cluster_summary_for_prompt(
    clusters: List[DenialCluster],
    denied_claims: List[JoinedClaim],
) -> List[Dict]:
    """Prepare cluster data for LLM summarisation."""
    total_denied = sum(c.claim_835.pc_ClaimAmount for c in denied_claims)
    result = []
    for cl in clusters:
        d = cl.to_dict()
        # Include sample claim details for context
        sample_claims = []
        for jc in cl.claims[:3]:  # max 3 samples per cluster
            sample_claims.append({
                "claim_id": jc.claim_id,
                "amount": jc.claim_835.pc_ClaimAmount,
                "procedure_codes": list(_get_procedure_codes(jc)),
                "diagnosis": jc.claim_837.ec_PrincipalDiagnosis,
                "service_date": jc.claim_837.ec_ServiceDateFrom,
                "has_prior_auth": bool(jc.claim_837.ec_PriorAuthorization),
                "delay_reason_code": jc.claim_837.ec_DelayReasonCode,
            })
        d["sample_claims"] = sample_claims
        d["pct_of_total_denied"] = round(
            cl.total_denied_amount / total_denied * 100, 1
        ) if total_denied else 0
        result.append(d)
    return result


def generate_rules_based_recommendation(cluster: DenialCluster) -> str:
    """Fast rules-based action recommendation without LLM call."""
    carc = cluster.key.carc_code
    actions = {
        "16":  "Identify missing fields from RARC codes and resubmit with corrected/complete data.",
        "252": "Gather and attach required documentation (medical records, operative reports) and resubmit.",
        "197": "Obtain retroactive prior authorization from payer. If unavailable, submit peer-to-peer appeal.",
        "4":   "Review modifier usage for all procedure codes. Correct modifier and resubmit.",
        "29":  "Check delay reason codes. If applicable, submit with delay reason code documentation.",
        "50":  "Compile clinical documentation supporting medical necessity. Submit with peer-to-peer request.",
        "18":  "Confirm whether this is a true duplicate or resubmission. If not duplicate, appeal with proof.",
        "97":  "Review bundling rules. If procedures are distinct, resubmit with modifier 59/XU/XE/XS/XP.",
        "96":  "Verify plan benefits. Consider patient billing if covered under secondary insurance.",
        "20":  "Verify COB order. Resubmit to correct primary payer with updated COB information.",
        "58":  "Add other insurance information and resubmit as COB claim.",
    }
    return actions.get(carc, "Review claim details, correct identified issues, and resubmit or appeal.")
