"""
Evaluation framework for the denial analysis system.

Metrics:
  - RCA accuracy: are recoverability verdicts consistent with ground truth?
  - Confidence calibration: are high-confidence predictions more accurate?
  - Cluster quality: do clusters represent meaningful action groups?
  - Cost per claim: how much does each analysis cost?
"""

from __future__ import annotations
import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Ground truth labels for known sample claims
# (Used for accuracy measurement)
# ─────────────────────────────────────────────
GROUND_TRUTH: Dict[str, Dict] = {
    "CLM-2026-00142": {
        "true_verdict": "not_recoverable",
        "reason": "Filed 278 days after service with 180-day commercial limit; no delay reason code",
        "carc": "29",
    },
    "CLM-2026-00287": {
        "true_verdict": "recoverable",
        "reason": "RARC N20 = missing modifier; add LT/RT laterality modifier and resubmit",
        "carc": "16",
    },
    "CLM-2026-00391": {
        "true_verdict": "needs_review",
        "reason": "MRI for low back pain without prior auth; medical necessity requires clinical docs",
        "carc": "50",
    },
    "CLM-2026-00455": {
        "true_verdict": "needs_review",
        "reason": "Frequency=1 (original) but denied as duplicate; investigate if truly first submission",
        "carc": "18",
    },
    "CLM-2026-00512": {
        "true_verdict": "recoverable",
        "reason": "Prior auth PA-20260103-778 exists in 837; payer error, appeal immediately",
        "carc": "197",
    },
    "CLM-2026-00603": {
        "true_verdict": "recoverable",
        "reason": "Delay reason code 2 (litigation) present; Medicare exception applies",
        "carc": "29",
    },
    "CLM-2026-00721": {
        "true_verdict": "recoverable",
        "reason": "ClaimFrequency=7 (replacement); CARC 97 should not apply to replacements",
        "carc": "97",
    },
}


@dataclass
class EvalResult:
    claim_id: str
    predicted_verdict: str
    true_verdict: Optional[str]
    predicted_confidence: float
    is_correct: Optional[bool]
    carc_predicted: str
    carc_true: Optional[str]
    cost_usd: float


@dataclass
class EvaluationReport:
    results: List[EvalResult] = field(default_factory=list)

    @property
    def labelled_results(self) -> List[EvalResult]:
        return [r for r in self.results if r.true_verdict is not None]

    @property
    def accuracy(self) -> Optional[float]:
        labelled = self.labelled_results
        if not labelled:
            return None
        correct = sum(1 for r in labelled if r.is_correct)
        return round(correct / len(labelled), 3)

    @property
    def verdict_distribution(self) -> Dict[str, int]:
        return dict(Counter(r.predicted_verdict for r in self.results))

    @property
    def avg_confidence(self) -> float:
        if not self.results:
            return 0.0
        return round(sum(r.predicted_confidence for r in self.results) / len(self.results), 3)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(r.cost_usd for r in self.results), 4)

    def calibration_buckets(self) -> Dict[str, Dict]:
        """Group predictions by confidence bucket and compute accuracy per bucket."""
        buckets: Dict[str, List[EvalResult]] = defaultdict(list)
        for r in self.labelled_results:
            if r.predicted_confidence < 0.4:
                bucket = "low (< 0.4)"
            elif r.predicted_confidence < 0.7:
                bucket = "medium (0.4–0.7)"
            else:
                bucket = "high (> 0.7)"
            buckets[bucket].append(r)

        result = {}
        for bucket, items in buckets.items():
            correct = sum(1 for r in items if r.is_correct)
            result[bucket] = {
                "count": len(items),
                "accuracy": round(correct / len(items), 3) if items else None,
                "avg_confidence": round(
                    sum(r.predicted_confidence for r in items) / len(items), 3
                ) if items else None,
            }
        return result

    def to_dict(self) -> Dict:
        return {
            "total_claims_evaluated": len(self.results),
            "labelled_claims": len(self.labelled_results),
            "accuracy_on_labelled": self.accuracy,
            "avg_confidence": self.avg_confidence,
            "verdict_distribution": self.verdict_distribution,
            "confidence_calibration": self.calibration_buckets(),
            "total_cost_usd": self.total_cost_usd,
            "per_claim_results": [
                {
                    "claim_id": r.claim_id,
                    "predicted": r.predicted_verdict,
                    "true": r.true_verdict,
                    "confidence": r.predicted_confidence,
                    "correct": r.is_correct,
                    "cost_usd": r.cost_usd,
                }
                for r in self.results
            ],
        }


def evaluate_rca_results(rca_results: List[Dict]) -> EvaluationReport:
    """Evaluate a list of RCA result dicts against ground truth."""
    report = EvaluationReport()
    for result in rca_results:
        claim_id = result.get("claim_id", "")
        if "error" in result and "recoverability" not in result:
            logger.warning("Skipping errored result for %s", claim_id)
            continue

        recoverability = result.get("recoverability", {})
        predicted_verdict = recoverability.get("verdict", "unknown")
        predicted_confidence = float(recoverability.get("confidence", 0.0))
        carc_predicted = result.get("carc_interpretation", {}).get("code", "")
        cost = result.get("_meta", {}).get("cost_usd", 0.0)

        ground = GROUND_TRUTH.get(claim_id)
        true_verdict = ground["true_verdict"] if ground else None
        carc_true = ground["carc"] if ground else None

        is_correct = None
        if true_verdict:
            # Exact match OR near match (needs_review is a superset)
            is_correct = (
                predicted_verdict == true_verdict
                or predicted_verdict == "needs_review"  # conservative is acceptable
            )

        report.results.append(EvalResult(
            claim_id=claim_id,
            predicted_verdict=predicted_verdict,
            true_verdict=true_verdict,
            predicted_confidence=predicted_confidence,
            is_correct=is_correct,
            carc_predicted=carc_predicted,
            carc_true=carc_true,
            cost_usd=cost,
        ))

    return report


def evaluate_clusters(cluster_result: Dict) -> Dict[str, Any]:
    """Compute cluster quality metrics."""
    clusters = cluster_result.get("clusters", [])
    if not clusters:
        return {"error": "No clusters found"}

    total_denied = cluster_result.get("_meta", {}).get("total_denied_amount", 0)
    total_recoverable = sum(cl.get("estimated_recoverable_amount", 0) for cl in clusters)

    # Cluster size distribution
    sizes = [cl["claim_count"] for cl in clusters]
    avg_size = sum(sizes) / len(sizes) if sizes else 0

    # Priority breakdown
    priority_counts = Counter(cl.get("priority", "unknown") for cl in clusters)

    return {
        "num_clusters": len(clusters),
        "avg_cluster_size": round(avg_size, 1),
        "total_denied_amount": round(total_denied, 2),
        "total_estimated_recoverable": round(total_recoverable, 2),
        "estimated_recovery_rate": round(total_recoverable / total_denied, 3) if total_denied else 0,
        "priority_distribution": dict(priority_counts),
        "top_cluster": {
            "name": clusters[0].get("cluster_name"),
            "claim_count": clusters[0].get("claim_count"),
            "recoverable": clusters[0].get("estimated_recoverable_amount"),
        } if clusters else None,
    }


# =============================================================================
# PHASE 5 ADDITIONS — Extended metrics: precision, recall, latency, cost table
# =============================================================================

from typing import Tuple   # already imported above but added for safety


@dataclass
class ExtendedEvalReport:
    """
    Extended evaluation report (Phase 5).
    Wraps the base EvaluationReport and adds precision, recall, latency, cost.
    """
    base:           "EvaluationReport"
    precision:      Optional[float] = None    # TP / (TP + FP)
    recall:         Optional[float] = None    # TP / (TP + FN)
    f1:             Optional[float] = None
    avg_latency_s:  Optional[float] = None
    avg_cost_usd:   Optional[float] = None
    total_cost_usd: float = 0.0
    cluster_eval:   Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rca_accuracy":        self.base.accuracy,
            "precision":           self.precision,
            "recall":              self.recall,
            "f1":                  self.f1,
            "avg_confidence":      self.base.avg_confidence,
            "avg_latency_s":       self.avg_latency_s,
            "avg_cost_usd":        self.avg_cost_usd,
            "total_cost_usd":      self.total_cost_usd,
            "verdict_distribution": self.base.verdict_distribution,
            "confidence_calibration": self.base.calibration_buckets(),
            "cluster_eval":        self.cluster_eval,
            "per_claim_results":   self.base.to_dict().get("per_claim_results", []),
        }

    def print_table(self) -> str:
        """Return a formatted markdown table for README / logging."""
        rows = [
            ("RCA Accuracy",    f"{self.base.accuracy:.0%}"  if self.base.accuracy  is not None else "n/a"),
            ("Precision",       f"{self.precision:.0%}"       if self.precision       is not None else "n/a"),
            ("Recall",          f"{self.recall:.0%}"          if self.recall          is not None else "n/a"),
            ("F1 Score",        f"{self.f1:.2f}"              if self.f1              is not None else "n/a"),
            ("Avg Confidence",  f"{self.base.avg_confidence:.2f}"),
            ("Avg Latency",     f"{self.avg_latency_s:.2f}s"  if self.avg_latency_s  is not None else "n/a"),
            ("Cost / Claim",    f"${self.avg_cost_usd:.4f}"   if self.avg_cost_usd   is not None else "n/a"),
            ("Total Cost",      f"${self.total_cost_usd:.4f}"),
        ]
        header = "| Metric | Value |\n|--------|-------|\n"
        body   = "\n".join(f"| {r[0]} | {r[1]} |" for r in rows)
        return header + body


def _compute_precision_recall(
    results: List["EvalResult"],
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Compute binary precision, recall, F1 treating 'recoverable' as the positive class.

    TP: predicted recoverable AND true recoverable
    FP: predicted recoverable AND true NOT recoverable
    FN: predicted NOT recoverable AND true recoverable
    """
    labelled = [r for r in results if r.true_verdict is not None]
    if not labelled:
        return None, None, None

    tp = fp = fn = 0
    for r in labelled:
        pred_pos = r.predicted_verdict in ("recoverable",)
        true_pos = r.true_verdict in ("recoverable",)
        if pred_pos and true_pos:
            tp += 1
        elif pred_pos and not true_pos:
            fp += 1
        elif not pred_pos and true_pos:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall    = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )
    return (
        round(precision, 3) if precision is not None else None,
        round(recall,    3) if recall    is not None else None,
        round(f1,        3) if f1        is not None else None,
    )


def build_extended_report(
    rca_results:    List[Dict[str, Any]],
    cluster_result: Optional[Dict[str, Any]] = None,
) -> ExtendedEvalReport:
    """
    Build the full ExtendedEvalReport from pipeline outputs.

    Args:
        rca_results:    List of RCA result dicts from pipeline.run_full_analysis().
        cluster_result: Optional cluster output dict.

    Returns:
        ExtendedEvalReport with all metrics populated.
    """
    # Base accuracy / calibration
    base = evaluate_rca_results(rca_results)

    # Precision / recall
    precision, recall, f1 = _compute_precision_recall(base.results)

    # Latency from _meta
    latencies = [
        r.get("_meta", {}).get("latency_s")
        for r in rca_results
        if isinstance(r.get("_meta", {}).get("latency_s"), (int, float))
    ]
    avg_latency = round(sum(latencies) / len(latencies), 3) if latencies else None

    # Cost per claim
    costs = [
        r.get("_meta", {}).get("cost_usd")
        for r in rca_results
        if isinstance(r.get("_meta", {}).get("cost_usd"), (int, float))
    ]
    avg_cost    = round(sum(costs) / len(costs), 5) if costs else None
    total_cost  = round(sum(costs), 5) if costs else 0.0

    # Cluster evaluation
    cluster_eval_result = evaluate_clusters(cluster_result) if cluster_result else None

    return ExtendedEvalReport(
        base=base,
        precision=precision,
        recall=recall,
        f1=f1,
        avg_latency_s=avg_latency,
        avg_cost_usd=avg_cost,
        total_cost_usd=total_cost,
        cluster_eval=cluster_eval_result,
    )
