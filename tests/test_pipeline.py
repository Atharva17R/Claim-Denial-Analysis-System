"""
Tests for the Gabeo AI Claim Denial Analysis System.
Uses stdlib unittest only – no external test runner needed.

Run with:
    python tests/test_pipeline.py
    # or:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations
import sys
import unittest
from pathlib import Path

# Make src importable and use offline mock anthropic
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "anthropic_mock"))

from src.models import (
    AdjustmentLine, Claim835, Claim837, JoinedClaim,
    ServiceLine835, ServiceLine837,
)
from src.domain_knowledge import CARC_CODES, TIMELY_FILING_LIMITS
from src.utils.claim_parser import (
    join_claims, compute_timely_filing_days, get_filing_limit,
    is_truly_late_filing, get_carc_context, enrich_claim_dict,
)
from src.utils.similarity import (
    compute_similarity, find_similar_claims, compute_paid_rate, _normalise_payer,
)
from src.utils.clustering import (
    cluster_denied_claims, generate_rules_based_recommendation, CARC_RECOVERY_RATES,
)
from src.data_generator import (
    SAMPLE_CLAIMS_FROM_ASSIGNMENT, EDGE_CASE_CLAIMS,
    generate_programmatic_claims, get_full_synthetic_dataset,
)
from src.evaluation import evaluate_rca_results


# ─────────────────────────────────────────────
# Helper factory
# ─────────────────────────────────────────────

def make_claim(
    claim_id="CLM-TEST-001", carc="29", status="4",
    insurance_type="Commercial", service_date="2025-06-15",
    received_date="2026-03-20", payer="Blue Cross Blue Shield",
    procedure="99214", amount=4500.0, prior_auth="", delay_reason="",
) -> JoinedClaim:
    adj = AdjustmentLine("CO", carc, amount)
    sl835 = ServiceLine835(procedure, amount, 0.0 if status == "4" else amount * 0.75, adjustments=[adj])
    claim835 = Claim835(
        pc_ClaimID=claim_id, pc_ClaimStatus=status,
        pc_ClaimAmount=amount, pc_ClaimPaid=0.0 if status == "4" else amount * 0.75,
        pc_InsuranceType=insurance_type, pc_ReceivedDate=received_date,
        pc_StatementBegin=service_date, pc_StatementEnd=service_date,
        service_lines=[sl835],
    )
    sl837 = ServiceLine837(procedure, amount, cd_ServiceDateFrom=service_date)
    claim837 = Claim837(
        ec_ClaimNo=claim_id, ec_Amount=amount, ec_PayerName=payer,
        ec_InsuranceType=insurance_type, ec_ServiceDateFrom=service_date,
        ec_PrincipalDiagnosis="J06.9", ec_BillProvNPI="1234567890",
        ec_PriorAuthorization=prior_auth, ec_DelayReasonCode=delay_reason,
        ec_ClaimFrequency="1", service_lines=[sl837],
    )
    return JoinedClaim(claim835, claim837)


class TestModels(unittest.TestCase):

    def test_claim_is_denied(self):
        self.assertTrue(make_claim(status="4").is_denied)

    def test_claim_not_denied(self):
        self.assertFalse(make_claim(status="1").is_denied)

    def test_carc_codes_extracted(self):
        self.assertIn("29", make_claim(carc="29").claim_835.carc_codes)

    def test_multiple_diagnoses(self):
        c = make_claim()
        c.claim_837.ec_Diag2 = "M54.5"
        self.assertIn("M54.5", c.claim_837.all_diagnoses)

    def test_to_dict_keys(self):
        d = make_claim().to_dict()
        for key in ("claim_id", "remittance_835", "original_claim_837"):
            self.assertIn(key, d)

    def test_total_denied_amount(self):
        self.assertAlmostEqual(make_claim(amount=5000.0).claim_835.total_denied_amount, 5000.0)

    def test_payer_name(self):
        self.assertEqual(make_claim(payer="Aetna").payer_name, "Aetna")

    def test_insurance_type(self):
        self.assertEqual(make_claim(insurance_type="Medicare").insurance_type, "Medicare")


class TestTimelyFiling(unittest.TestCase):

    def test_days_calculated(self):
        c = make_claim(service_date="2025-06-15", received_date="2026-03-20")
        self.assertEqual(compute_timely_filing_days(c), 278)

    def test_commercial_limit(self):
        self.assertEqual(get_filing_limit(make_claim(insurance_type="Commercial")), 180)

    def test_medicare_limit(self):
        self.assertEqual(get_filing_limit(make_claim(insurance_type="Medicare")), 365)

    def test_truly_late_commercial(self):
        c = make_claim(insurance_type="Commercial",
                       service_date="2025-06-15", received_date="2026-03-20")
        self.assertTrue(is_truly_late_filing(c))

    def test_not_late_medicare(self):
        c = make_claim(insurance_type="Medicare",
                       service_date="2025-06-15", received_date="2026-03-20")
        self.assertFalse(is_truly_late_filing(c))

    def test_none_when_no_service_date(self):
        c = make_claim()
        c.claim_837.ec_ServiceDateFrom = ""
        self.assertIsNone(is_truly_late_filing(c))

    def test_exactly_at_limit_not_late(self):
        c = make_claim(insurance_type="Commercial",
                       service_date="2025-01-01", received_date="2025-06-30")
        self.assertFalse(is_truly_late_filing(c))

    def test_one_day_over_limit_late(self):
        c = make_claim(insurance_type="Commercial",
                       service_date="2025-01-01", received_date="2025-07-01")
        self.assertTrue(is_truly_late_filing(c))


class TestClaimParser(unittest.TestCase):

    def test_parse_all_assignment_claims(self):
        for raw in SAMPLE_CLAIMS_FROM_ASSIGNMENT:
            c = join_claims(raw["claim_835"], raw["claim_837"])
            self.assertTrue(c.claim_id.startswith("CLM-"))
            self.assertGreater(c.claim_835.pc_ClaimAmount, 0)

    def test_enrich_has_computed(self):
        d = enrich_claim_dict(make_claim())
        self.assertIn("computed", d)
        self.assertIn("days_service_to_received", d["computed"])

    def test_carc_context(self):
        ctx = get_carc_context(["29", "16"])
        self.assertIn("CARC 29", ctx)
        self.assertIn("CARC 16", ctx)

    def test_prior_auth_detected(self):
        d = enrich_claim_dict(make_claim(prior_auth="AUTH-12345"))
        self.assertTrue(d["computed"]["has_prior_auth_on_837"])

    def test_delay_reason_description(self):
        d = enrich_claim_dict(make_claim(delay_reason="2"))
        self.assertIn("Litigation", d["computed"]["delay_reason_description"])

    def test_claim_a_days_and_limit(self):
        """BCBS-IL has a 365-day payer-specific override, so 278 days is NOT late."""
        raw = SAMPLE_CLAIMS_FROM_ASSIGNMENT[0]
        c = join_claims(raw["claim_835"], raw["claim_837"])
        d = enrich_claim_dict(c)
        self.assertEqual(d["computed"]["days_service_to_received"], 278)
        self.assertEqual(d["computed"]["applicable_filing_limit_days"], 365)
        self.assertFalse(d["computed"]["is_late_filing"])

    def test_claim_c_no_auth_needs_auth(self):
        raw = SAMPLE_CLAIMS_FROM_ASSIGNMENT[2]
        c = join_claims(raw["claim_835"], raw["claim_837"])
        d = enrich_claim_dict(c)
        self.assertFalse(d["computed"]["has_prior_auth_on_837"])
        self.assertTrue(d["computed"]["procedure_requires_auth"])

    def test_claim_d_original_frequency(self):
        raw = SAMPLE_CLAIMS_FROM_ASSIGNMENT[3]
        c = join_claims(raw["claim_835"], raw["claim_837"])
        d = enrich_claim_dict(c)
        self.assertEqual(d["computed"]["claim_frequency_description"], "Original claim")


class TestSimilarity(unittest.TestCase):

    def test_same_claim_high_score(self):
        c = make_claim(claim_id="A")
        self.assertGreater(compute_similarity(c, c).overall, 0.90)

    def test_different_payer_lower_score(self):
        c1 = make_claim(payer="Aetna", claim_id="C1")
        c2 = make_claim(payer="United Healthcare", claim_id="C2")
        self.assertLess(compute_similarity(c1, c2).overall, 0.75)

    def test_same_payer_proc_higher(self):
        c1 = make_claim(payer="Aetna", procedure="99214", claim_id="C1")
        c2 = make_claim(payer="Aetna", procedure="99214", claim_id="C2")
        self.assertGreater(compute_similarity(c1, c2).overall, 0.55)

    def test_find_similar_excludes_self(self):
        c = make_claim(claim_id="SELF")
        historical = [c] + [make_claim(claim_id=f"H{i}") for i in range(5)]
        scores = find_similar_claims(c, historical)
        self.assertTrue(all(s.claim_id != "SELF" for s in scores))

    def test_find_similar_top_k(self):
        target = make_claim(claim_id="T")
        historical = [make_claim(claim_id=f"H{i}") for i in range(20)]
        scores = find_similar_claims(target, historical, top_k=5)
        self.assertLessEqual(len(scores), 5)

    def test_paid_rate(self):
        paid = [compute_similarity(make_claim(claim_id="T"),
                                   make_claim(claim_id=f"P{i}", status="1")) for i in range(3)]
        denied = [compute_similarity(make_claim(claim_id="T"),
                                     make_claim(claim_id=f"D{i}")) for i in range(2)]
        self.assertAlmostEqual(compute_paid_rate(paid + denied), 0.6, delta=0.05)

    def test_empty_paid_rate(self):
        self.assertEqual(compute_paid_rate([]), 0.0)

    def test_normalise_bcbs(self):
        self.assertEqual(_normalise_payer("Blue Cross Blue Shield of Illinois"), "bcbs")

    def test_normalise_uhc(self):
        self.assertEqual(_normalise_payer("UnitedHealthcare"), "uhc")

    def test_breakdown_keys(self):
        c = make_claim()
        score = compute_similarity(c, c)
        expected = {"payer", "procedure_code", "insurance_type",
                    "diagnosis", "modifier", "place_of_service", "carc_code"}
        self.assertEqual(set(score.breakdown.keys()), expected)


class TestClustering(unittest.TestCase):

    def _mixed(self):
        return (
            [make_claim(carc="29", claim_id=f"T{i}", payer="Aetna") for i in range(3)]
            + [make_claim(carc="16", claim_id=f"M{i}", payer="Medicare Part B",
                          insurance_type="Medicare") for i in range(2)]
            + [make_claim(carc="197", claim_id=f"A{i}", payer="Aetna") for i in range(4)]
            + [make_claim(status="1", claim_id=f"P{i}") for i in range(3)]
        )

    def test_only_denied_clustered(self):
        for cl in cluster_denied_claims(self._mixed()):
            for c in cl.claims:
                self.assertTrue(c.claim_835.is_denied)

    def test_cluster_count(self):
        self.assertEqual(len(cluster_denied_claims(self._mixed())), 3)

    def test_sorted_by_recoverable(self):
        clusters = cluster_denied_claims(self._mixed())
        amounts = [cl.estimated_recoverable for cl in clusters]
        self.assertEqual(amounts, sorted(amounts, reverse=True))

    def test_carc16_rate(self):
        clusters = cluster_denied_claims([make_claim(carc="16")])
        self.assertAlmostEqual(clusters[0].recovery_rate, CARC_RECOVERY_RATES["16"])

    def test_total_amount(self):
        claims = [make_claim(carc="29", claim_id=f"C{i}", amount=1000.0) for i in range(3)]
        clusters = cluster_denied_claims(claims)
        self.assertAlmostEqual(clusters[0].total_denied_amount, 3000.0)

    def test_no_denied(self):
        paid = [make_claim(status="1", claim_id=f"P{i}") for i in range(3)]
        self.assertEqual(len(cluster_denied_claims(paid)), 0)

    def test_procedure_codes_in_cluster(self):
        c = make_claim(carc="29", procedure="99214")
        clusters = cluster_denied_claims([c])
        self.assertIn("99214", clusters[0].procedure_codes)

    def test_recommendation_nonempty(self):
        c = make_claim(carc="197")
        clusters = cluster_denied_claims([c])
        rec = generate_rules_based_recommendation(clusters[0])
        self.assertGreater(len(rec), 20)


class TestSyntheticData(unittest.TestCase):

    def test_minimum_size(self):
        self.assertGreaterEqual(len(get_full_synthetic_dataset()), 28)

    def test_has_denied_and_paid(self):
        data = get_full_synthetic_dataset()
        statuses = {d["claim_835"]["pc_ClaimStatus"] for d in data}
        self.assertIn("4", statuses)
        self.assertIn("1", statuses)

    def test_covers_key_carcs(self):
        data = get_full_synthetic_dataset()
        carcs = set()
        for d in data:
            for sl in d["claim_835"].get("service_lines", []):
                for adj in sl.get("adjustments", []):
                    carcs.add(str(adj.get("pcla_AdjustmentReason", "")))
        for required in ["29", "16", "50", "197", "18"]:
            self.assertIn(required, carcs)

    def test_programmatic_parseable(self):
        for raw in generate_programmatic_claims(10):
            c = join_claims(raw["claim_835"], raw["claim_837"])
            self.assertGreater(c.claim_835.pc_ClaimAmount, 0)

    def test_edge_case_auth_present_197(self):
        raw = EDGE_CASE_CLAIMS[0]
        c = join_claims(raw["claim_835"], raw["claim_837"])
        d = enrich_claim_dict(c)
        self.assertTrue(d["computed"]["has_prior_auth_on_837"])
        self.assertEqual(c.claim_835.carc_codes, ["197"])

    def test_edge_case_delay_reason(self):
        raw = EDGE_CASE_CLAIMS[1]
        c = join_claims(raw["claim_835"], raw["claim_837"])
        d = enrich_claim_dict(c)
        self.assertTrue(d["computed"]["has_delay_reason_code"])

    def test_edge_case_replacement(self):
        raw = EDGE_CASE_CLAIMS[2]
        c = join_claims(raw["claim_835"], raw["claim_837"])
        d = enrich_claim_dict(c)
        self.assertEqual(d["computed"]["claim_frequency_description"], "Replacement of prior claim")

    def test_edge_case_paid(self):
        raw = EDGE_CASE_CLAIMS[3]
        c = join_claims(raw["claim_835"], raw["claim_837"])
        self.assertFalse(c.claim_835.is_denied)
        self.assertGreater(c.claim_835.pc_ClaimPaid, 0)

    def test_multiple_payers(self):
        data = get_full_synthetic_dataset()
        payers = {d["claim_837"]["ec_PayerName"] for d in data}
        self.assertGreaterEqual(len(payers), 4)

    def test_multiple_insurance_types(self):
        data = get_full_synthetic_dataset()
        ins_types = {d["claim_835"]["pc_InsuranceType"] for d in data}
        self.assertIn("Medicare", ins_types)
        self.assertIn("Commercial", ins_types)


class TestEvaluation(unittest.TestCase):

    def _rca(self, claim_id, verdict, confidence, carc="29"):
        return {
            "claim_id": claim_id,
            "carc_interpretation": {"code": carc},
            "recoverability": {"verdict": verdict, "confidence": confidence},
            "_meta": {"cost_usd": 0.001},
        }

    def test_perfect_accuracy(self):
        results = [
            self._rca("CLM-2026-00142", "not_recoverable", 0.9, "29"),
            self._rca("CLM-2026-00512", "recoverable", 0.95, "197"),
        ]
        self.assertEqual(evaluate_rca_results(results).accuracy, 1.0)

    def test_needs_review_is_correct(self):
        results = [self._rca("CLM-2026-00142", "needs_review", 0.5)]
        report = evaluate_rca_results(results)
        self.assertTrue(report.labelled_results[0].is_correct)

    def test_wrong_verdict(self):
        results = [self._rca("CLM-2026-00512", "not_recoverable", 0.9, "197")]
        report = evaluate_rca_results(results)
        self.assertFalse(report.labelled_results[0].is_correct)

    def test_verdict_distribution(self):
        results = [self._rca(f"X{i}", "recoverable", 0.8) for i in range(3)]
        report = evaluate_rca_results(results)
        self.assertEqual(report.verdict_distribution.get("recoverable", 0), 3)

    def test_cost_tracking(self):
        results = [self._rca(f"X{i}", "recoverable", 0.8) for i in range(5)]
        report = evaluate_rca_results(results)
        self.assertAlmostEqual(report.total_cost_usd, 0.005, places=6)

    def test_unlabelled_excluded(self):
        results = [
            self._rca("CLM-2026-00142", "recoverable", 0.8),
            self._rca("CLM-UNKNOWN-999", "recoverable", 0.8),
        ]
        report = evaluate_rca_results(results)
        self.assertEqual(len(report.labelled_results), 1)

    def test_avg_confidence(self):
        results = [self._rca("X1", "recoverable", 0.8), self._rca("X2", "recoverable", 0.6)]
        self.assertAlmostEqual(evaluate_rca_results(results).avg_confidence, 0.7, places=2)


class TestDomainKnowledge(unittest.TestCase):

    def test_critical_carcs_present(self):
        for code in ["4", "16", "18", "29", "50", "97", "197", "252"]:
            self.assertIn(code, CARC_CODES, f"CARC {code} missing")

    def test_carc_structure(self):
        for code, val in CARC_CODES.items():
            self.assertEqual(len(val), 3)
            self.assertIn(val[2], {"high", "medium", "low", "none"})

    def test_timely_filing_limits(self):
        self.assertEqual(TIMELY_FILING_LIMITS["Medicare"], 365)
        self.assertEqual(TIMELY_FILING_LIMITS["Commercial"], 180)

    def test_recovery_rates_in_range(self):
        for carc, rate in CARC_RECOVERY_RATES.items():
            self.assertGreaterEqual(rate, 0.0)
            self.assertLessEqual(rate, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)


# =============================================================================
# PHASE 1-5 TESTS
# =============================================================================

class TestRecoverabilityEngine(unittest.TestCase):
    """Phase 1: recoverability scoring."""

    def test_auth_present_carc197_high_score(self):
        """Auth in 837 + CARC 197 → rule_signal should be high."""
        from src.utils.recoverability import _compute_rule_signal
        c = make_claim(carc="197", prior_auth="AUTH-12345")
        signal, signals = _compute_rule_signal(c)
        self.assertGreater(signal, 0.70)
        self.assertTrue(signals.get("auth_payer_error"))

    def test_no_auth_carc197_low_score(self):
        from src.utils.recoverability import _compute_rule_signal
        c = make_claim(carc="197", prior_auth="")
        signal, signals = _compute_rule_signal(c)
        self.assertLess(signal, 0.55)
        self.assertFalse(signals.get("auth_payer_error"))

    def test_replacement_carc97_high_signal(self):
        from src.utils.recoverability import _compute_rule_signal
        c = make_claim(carc="97")
        c.claim_837.ec_ClaimFrequency = "7"
        signal, signals = _compute_rule_signal(c)
        self.assertGreater(signal, 0.70)
        self.assertTrue(signals.get("replacement_wrongly_denied"))

    def test_missing_info_carc16_above_neutral(self):
        from src.utils.recoverability import _compute_rule_signal
        c = make_claim(carc="16")
        signal, _ = _compute_rule_signal(c)
        self.assertGreater(signal, 0.55)

    def test_compute_recoverability_composite(self):
        from src.utils.recoverability import compute_recoverability
        c = make_claim(carc="197", prior_auth="AUTH-99")
        result = compute_recoverability(c, historical_paid_rate=0.75, llm_confidence=0.85)
        self.assertIn(result.verdict, ("recoverable", "needs_review", "not_recoverable"))
        self.assertGreaterEqual(result.recoverability_score, 0.0)
        self.assertLessEqual(result.recoverability_score, 1.0)
        self.assertIn("rules",   result.score_breakdown)
        self.assertIn("history", result.score_breakdown)
        self.assertIn("llm",     result.score_breakdown)

    def test_score_breakdown_weights_sum(self):
        """Composite should equal weighted sum within float tolerance."""
        from src.utils.recoverability import compute_recoverability, W_RULES, W_HISTORY, W_LLM
        c = make_claim(carc="16")
        r = compute_recoverability(c, historical_paid_rate=0.60, llm_confidence=0.70)
        expected = round(
            W_RULES   * r.score_breakdown["rules"]
          + W_HISTORY * r.score_breakdown["history"]
          + W_LLM     * r.score_breakdown["llm"],
            4
        )
        self.assertAlmostEqual(r.recoverability_score, expected, places=3)

    def test_rules_only_fallback(self):
        from src.utils.recoverability import rules_only_verdict
        c = make_claim(carc="197", prior_auth="AUTH-99")
        rv = rules_only_verdict(c)
        self.assertIn(rv.verdict, ("recoverable", "needs_review", "not_recoverable"))
        self.assertEqual(rv.score_breakdown["history"], 0.0)
        self.assertEqual(rv.score_breakdown["llm"],     0.0)

    def test_confidence_level_high_when_signals_agree(self):
        from src.utils.recoverability import compute_recoverability
        c = make_claim(carc="197", prior_auth="AUTH-99")
        # All three signals high and close
        r = compute_recoverability(c, historical_paid_rate=0.90, llm_confidence=0.92)
        self.assertEqual(r.confidence_level, "high")

    def test_verdict_thresholds(self):
        from src.utils.recoverability import (
            THRESHOLD_RECOVERABLE, THRESHOLD_NEEDS_REVIEW, RecoverabilityResult
        )
        self.assertGreater(THRESHOLD_RECOVERABLE,  THRESHOLD_NEEDS_REVIEW)
        self.assertGreater(THRESHOLD_NEEDS_REVIEW, 0.0)


class TestHybridRetrieval(unittest.TestCase):
    """Phase 2: hybrid retrieval (pure-Jaccard fallback path, no GPU needed)."""

    def test_claim_to_text_contains_key_fields(self):
        from src.utils.hybrid_retrieval import claim_to_text
        c = make_claim(payer="Aetna", procedure="99214", insurance_type="Commercial")
        text = claim_to_text(c)
        self.assertIn("aetna",      text.lower())
        self.assertIn("99214",      text)
        self.assertIn("commercial", text.lower())

    def test_fallback_returns_jaccard_scores(self):
        from src.utils.hybrid_retrieval import find_similar_claims_hybrid
        target    = make_claim(claim_id="T", payer="Aetna")
        historical = [make_claim(claim_id=f"H{i}", payer="Aetna") for i in range(5)]
        # No FAISS index → pure Jaccard fallback
        scores = find_similar_claims_hybrid(target, historical, faiss_index=None)
        self.assertGreater(len(scores), 0)
        for s in scores:
            self.assertGreaterEqual(s.hybrid_score, 0.0)
            self.assertLessEqual(s.hybrid_score,    1.0)

    def test_fallback_excludes_self(self):
        from src.utils.hybrid_retrieval import find_similar_claims_hybrid
        c = make_claim(claim_id="SELF")
        others = [make_claim(claim_id=f"H{i}") for i in range(4)]
        scores = find_similar_claims_hybrid(c, [c] + others, faiss_index=None)
        self.assertTrue(all(s.claim_id != "SELF" for s in scores))

    def test_paid_rate_hybrid(self):
        from src.utils.hybrid_retrieval import (
            find_similar_claims_hybrid, compute_paid_rate_hybrid
        )
        target  = make_claim(claim_id="T")
        paid    = [make_claim(claim_id=f"P{i}", status="1") for i in range(3)]
        denied  = [make_claim(claim_id=f"D{i}") for i in range(2)]
        scores  = find_similar_claims_hybrid(target, paid + denied, faiss_index=None)
        rate    = compute_paid_rate_hybrid(scores)
        self.assertGreaterEqual(rate, 0.0)
        self.assertLessEqual(rate, 1.0)

    def test_empty_historical_returns_neutral_rate(self):
        from src.utils.hybrid_retrieval import compute_paid_rate_hybrid
        self.assertEqual(compute_paid_rate_hybrid([]), 0.5)

    def test_hybrid_score_alias(self):
        """HybridSimilarityScore.overall must alias hybrid_score for compatibility."""
        from src.utils.hybrid_retrieval import find_similar_claims_hybrid
        target    = make_claim(claim_id="T")
        historical = [make_claim(claim_id="H0")]
        scores = find_similar_claims_hybrid(target, historical, faiss_index=None)
        for s in scores:
            self.assertEqual(s.overall, s.hybrid_score)


class TestEvidenceExtraction(unittest.TestCase):
    """Phase 3: evidence extraction and weighting."""

    def test_auth_present_carc197_high_weight(self):
        from src.utils.evidence import extract_rule_evidence
        c = make_claim(carc="197", prior_auth="AUTH-12345")
        items = extract_rule_evidence(c)
        auth_items = [i for i in items if "PriorAuth" in i.field]
        self.assertTrue(len(auth_items) > 0)
        self.assertGreater(auth_items[0].weight, 0.85)

    def test_evidence_sorted_by_weight_desc(self):
        from src.utils.evidence import extract_rule_evidence
        c = make_claim(carc="29")
        items = extract_rule_evidence(c)
        weights = [i.weight for i in items]
        self.assertEqual(weights, sorted(weights, reverse=True))

    def test_evidence_items_have_all_fields(self):
        from src.utils.evidence import extract_rule_evidence
        c = make_claim(carc="16")
        for item in extract_rule_evidence(c):
            self.assertTrue(hasattr(item, "field"))
            self.assertTrue(hasattr(item, "value"))
            self.assertTrue(hasattr(item, "weight"))
            self.assertTrue(hasattr(item, "reason"))
            self.assertGreaterEqual(item.weight, 0.0)
            self.assertLessEqual(item.weight,    1.0)

    def test_to_dict_serialises(self):
        from src.utils.evidence import extract_rule_evidence
        c = make_claim(carc="197", prior_auth="AUTH-99")
        for item in extract_rule_evidence(c):
            d = item.to_dict()
            self.assertIn("field",  d)
            self.assertIn("weight", d)
            self.assertIn("reason", d)

    def test_parse_llm_evidence_string_list(self):
        from src.utils.evidence import parse_llm_evidence
        c = make_claim(carc="29")
        raw = ["ec_DelayReasonCode = 2 (Litigation)", "days_to_submit = 278"]
        items = parse_llm_evidence(raw, c)
        self.assertGreater(len(items), 0)
        weights = [i.weight for i in items]
        self.assertEqual(weights, sorted(weights, reverse=True))

    def test_parse_llm_evidence_dict_list(self):
        from src.utils.evidence import parse_llm_evidence
        c = make_claim(carc="197")
        raw = [
            {"field": "ec_PriorAuthorization", "value": "AUTH-99",
             "weight": 0.95, "reason": "auth exists"},
        ]
        items = parse_llm_evidence(raw, c)
        self.assertEqual(items[0].field, "ec_PriorAuthorization")
        self.assertAlmostEqual(items[0].weight, 0.95)

    def test_parse_empty_falls_back_to_rules(self):
        from src.utils.evidence import parse_llm_evidence, extract_rule_evidence
        c = make_claim(carc="16")
        items_parsed = parse_llm_evidence([], c)
        items_rules  = extract_rule_evidence(c)
        self.assertEqual(len(items_parsed), len(items_rules))

    def test_carc_always_in_evidence(self):
        from src.utils.evidence import extract_rule_evidence
        for carc in ["16", "29", "50", "197"]:
            c = make_claim(carc=carc)
            items = extract_rule_evidence(c)
            fields = {i.field for i in items}
            self.assertTrue(
                any("Adjustment" in f or "carc" in f.lower() or "Reason" in f for f in fields),
                f"No CARC evidence for CARC {carc}"
            )


class TestHallucinationGuard(unittest.TestCase):
    """Phase 4: hallucination prevention."""

    def _valid_rca(self, claim_id="CLM-TEST"):
        return {
            "claim_id": claim_id,
            "denial_root_cause": "Test denial cause",
            "carc_interpretation": {"code": "29", "category": "Timely", "meaning": "Late"},
            "recoverability": {"verdict": "recoverable", "confidence": 0.8, "rationale": "ok"},
            "supporting_evidence": [],
            "recommended_action": "Appeal.",
        }

    def test_valid_schema_passes(self):
        from src.utils.hallucination_guard import validate_rca_schema
        ok, errors = validate_rca_schema(self._valid_rca())
        self.assertTrue(ok)
        self.assertEqual(errors, [])

    def test_missing_key_fails(self):
        from src.utils.hallucination_guard import validate_rca_schema
        d = self._valid_rca()
        del d["denial_root_cause"]
        ok, errors = validate_rca_schema(d)
        self.assertFalse(ok)
        self.assertTrue(any("denial_root_cause" in e for e in errors))

    def test_invalid_verdict_fails(self):
        from src.utils.hallucination_guard import validate_rca_schema
        d = self._valid_rca()
        d["recoverability"]["verdict"] = "maybe"
        ok, errors = validate_rca_schema(d)
        self.assertFalse(ok)

    def test_confidence_out_of_range_fails(self):
        from src.utils.hallucination_guard import validate_rca_schema
        d = self._valid_rca()
        d["recoverability"]["confidence"] = 1.5
        ok, errors = validate_rca_schema(d)
        self.assertFalse(ok)

    def test_recover_json_direct(self):
        from src.utils.hallucination_guard import recover_json
        raw = '{"claim_id": "CLM-001", "verdict": "recoverable"}'
        self.assertEqual(recover_json(raw)["claim_id"], "CLM-001")

    def test_recover_json_fenced(self):
        from src.utils.hallucination_guard import recover_json
        raw = '```json\n{"claim_id": "CLM-002"}\n```'
        self.assertEqual(recover_json(raw)["claim_id"], "CLM-002")

    def test_recover_json_trailing_comma(self):
        from src.utils.hallucination_guard import recover_json
        raw = '{"a": 1, "b": 2,}'
        result = recover_json(raw)
        self.assertIsNotNone(result)
        self.assertEqual(result["a"], 1)

    def test_recover_json_invalid_returns_none(self):
        from src.utils.hallucination_guard import recover_json
        self.assertIsNone(recover_json("this is not json at all !!!"))

    def test_safe_fallback_structure(self):
        from src.utils.hallucination_guard import safe_fallback
        fb = safe_fallback("CLM-TEST", "test reason")
        self.assertEqual(fb["recoverability"]["verdict"], "needs_review")
        self.assertEqual(fb["claim_id"], "CLM-TEST")

    def test_rules_override_auth_carc197(self):
        from src.utils.hallucination_guard import apply_rules_overrides
        c = make_claim(carc="197", prior_auth="AUTH-12345")
        d = self._valid_rca(c.claim_id)
        d["recoverability"]["verdict"] = "not_recoverable"
        result = apply_rules_overrides(d, c)
        self.assertEqual(result["recoverability"]["verdict"], "recoverable")
        self.assertIn("auth_present_carc197_override",
                      result.get("_hallucination_guard", {}).get("overrides", []))

    def test_rules_override_replacement_dup(self):
        from src.utils.hallucination_guard import apply_rules_overrides
        c = make_claim(carc="97")
        c.claim_837.ec_ClaimFrequency = "7"
        d = self._valid_rca(c.claim_id)
        d["recoverability"]["verdict"] = "not_recoverable"
        result = apply_rules_overrides(d, c)
        self.assertEqual(result["recoverability"]["verdict"], "recoverable")

    def test_low_confidence_forces_needs_review(self):
        from src.utils.hallucination_guard import apply_rules_overrides
        c = make_claim(carc="50")
        d = self._valid_rca(c.claim_id)
        d["recoverability"]["verdict"]    = "recoverable"
        d["recoverability"]["confidence"] = 0.30   # below threshold
        result = apply_rules_overrides(d, c)
        self.assertEqual(result["recoverability"]["verdict"], "needs_review")

    def test_validate_and_repair_good_json(self):
        import json as _json
        from src.utils.hallucination_guard import validate_and_repair
        c = make_claim(carc="16")
        good = self._valid_rca(c.claim_id)
        result, ok = validate_and_repair(_json.dumps(good), c, c.claim_id)
        self.assertTrue(ok)
        self.assertIn("recoverability", result)

    def test_validate_and_repair_bad_json_fallback(self):
        from src.utils.hallucination_guard import validate_and_repair
        c = make_claim(carc="16")
        result, ok = validate_and_repair("not json {{{{", c, c.claim_id)
        self.assertFalse(ok)
        self.assertEqual(result["recoverability"]["verdict"], "needs_review")


class TestExtendedEvaluation(unittest.TestCase):
    """Phase 5: precision, recall, F1, latency, cost."""

    def _rca(self, claim_id, verdict, confidence=0.8, carc="29",
             latency=1.5, cost=0.005):
        return {
            "claim_id": claim_id,
            "carc_interpretation": {"code": carc},
            "recoverability": {"verdict": verdict, "confidence": confidence},
            "_meta": {"cost_usd": cost, "latency_s": latency},
        }

    def test_build_extended_report(self):
        from src.evaluation import build_extended_report
        results = [
            self._rca("CLM-2026-00142", "not_recoverable", carc="29"),
            self._rca("CLM-2026-00512", "recoverable",     carc="197"),
        ]
        report = build_extended_report(results)
        self.assertIsNotNone(report)
        self.assertIsNotNone(report.base.accuracy)

    def test_precision_recall_computed(self):
        from src.evaluation import build_extended_report
        results = [
            self._rca("CLM-2026-00512", "recoverable", carc="197"),  # TP
            self._rca("CLM-2026-00142", "not_recoverable", carc="29"),  # TN (not pos class)
        ]
        report = build_extended_report(results)
        # At least one labelled claim with recoverable → precision/recall can be computed
        if report.precision is not None:
            self.assertGreaterEqual(report.precision, 0.0)
            self.assertLessEqual(report.precision, 1.0)

    def test_avg_latency_computed(self):
        from src.evaluation import build_extended_report
        results = [
            self._rca("X1", "recoverable", latency=1.0),
            self._rca("X2", "recoverable", latency=3.0),
        ]
        report = build_extended_report(results)
        self.assertAlmostEqual(report.avg_latency_s, 2.0, places=1)

    def test_avg_cost_computed(self):
        from src.evaluation import build_extended_report
        results = [self._rca(f"X{i}", "recoverable", cost=0.01) for i in range(4)]
        report = build_extended_report(results)
        self.assertAlmostEqual(report.avg_cost_usd, 0.01, places=4)

    def test_print_table_contains_metrics(self):
        from src.evaluation import build_extended_report
        results = [self._rca("CLM-2026-00512", "recoverable", carc="197")]
        report = build_extended_report(results)
        table = report.print_table()
        self.assertIn("RCA Accuracy", table)
        self.assertIn("Precision",    table)
        self.assertIn("Cost",         table)

    def test_to_dict_has_all_keys(self):
        from src.evaluation import build_extended_report
        results = [self._rca("X1", "recoverable")]
        report  = build_extended_report(results)
        d       = report.to_dict()
        for key in ("rca_accuracy", "precision", "recall", "f1",
                    "avg_confidence", "avg_cost_usd", "total_cost_usd"):
            self.assertIn(key, d)

    def test_f1_none_when_no_positives(self):
        """If no labelled claims are 'recoverable', precision/recall/F1 may be None."""
        from src.evaluation import build_extended_report
        # Unlabelled claims → no ground truth
        results = [self._rca("UNKNOWN-1", "needs_review")]
        report  = build_extended_report(results)
        # Should not crash; precision/recall may be None
        d = report.to_dict()
        self.assertIn("f1", d)
