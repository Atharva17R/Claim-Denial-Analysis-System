"""
Main pipeline orchestrator – ties together all three problem solutions.

Updated in Phase 1-5 to include:
  - Recoverability scoring engine (Phase 1)
  - Hybrid FAISS + Jaccard retrieval (Phase 2, optional)
  - Weighted evidence extraction (Phase 3)
  - Hallucination prevention layer (Phase 4)
  - Extended evaluation output (Phase 5)

All existing public methods are preserved with identical signatures.
New capabilities are additive and activated automatically.
"""

from __future__ import annotations
import json
import logging
import time
from typing import Any, Dict, List, Optional

from src.models import JoinedClaim
from src.utils.claude_client import ClaudeClient
from src.utils.claim_parser import (
    enrich_claim_dict,
    get_carc_context,
    get_rarc_context,
)
from src.utils.similarity import (
    find_similar_claims,
    compute_paid_rate,
    identify_payer_pattern,
    format_historical_context_for_prompt,
    _get_procedure_codes,
)
from src.utils.clustering import (
    cluster_denied_claims,
    build_cluster_summary_for_prompt,
    generate_rules_based_recommendation,
)
from src.prompts.claim_analysis_prompts import (
    SYSTEM_PROMPT_RCA,
    SYSTEM_PROMPT_PATTERN,
    SYSTEM_PROMPT_CLUSTER,
    build_rca_prompt,
    build_pattern_prompt,
    build_cluster_prompt,
)
# Phase 1: recoverability scoring
from src.utils.recoverability import (
    compute_recoverability,
    rules_only_verdict,
)
# Phase 2: hybrid retrieval
from src.utils.hybrid_retrieval import (
    ClaimFAISSIndex,
    find_similar_claims_hybrid,
    compute_paid_rate_hybrid,
    format_hybrid_context_for_prompt,
    _EMBEDDING_AVAILABLE,
)
# Phase 3: evidence weighting
from src.utils.evidence import parse_llm_evidence, extract_rule_evidence
# Phase 4: hallucination prevention
from src.utils.hallucination_guard import (
    validate_and_repair,
    safe_fallback,
    rules_only_verdict as _guard_rules_only,
)

logger = logging.getLogger(__name__)


class DenialAnalysisPipeline:
    """
    End-to-end pipeline for:
      Problem 1 – Root cause analysis (per claim)
      Problem 2 – Historical pattern matching (per claim)
      Problem 3 – Denial clustering & batch intelligence (batch)

    Phases 1-5 improvements are integrated transparently.
    """

    def __init__(
        self,
        model:       str  = "claude-sonnet-4-20250514",
        use_faiss:   bool = True,   # Phase 2: enable if deps available
    ):
        self.llm        = ClaudeClient(model=model)
        self._use_faiss = use_faiss and _EMBEDDING_AVAILABLE
        self._faiss_idx: Optional[ClaimFAISSIndex] = None

    # ── FAISS index management ─────────────────────────────────────────────
    def build_faiss_index(self, claims: List[JoinedClaim]) -> None:
        """Build the FAISS embedding index from a list of historical claims."""
        if not self._use_faiss:
            return
        self._faiss_idx = ClaimFAISSIndex()
        self._faiss_idx.build(claims)

    # ──────────────────────────────────────────────────────────────────────
    # Problem 1: Root Cause Analysis
    # ──────────────────────────────────────────────────────────────────────
    def analyse_denial(
        self,
        claim:              JoinedClaim,
        historical_paid_rate: float = 0.5,  # Phase 1: injected by caller
    ) -> Dict[str, Any]:
        """
        Perform AI-powered root cause analysis on a single denied claim.

        Now includes:
          - Phase 1: recoverability scoring (rules + history + LLM)
          - Phase 3: weighted evidence extraction
          - Phase 4: hallucination prevention
        """
        if not claim.claim_835.is_denied:
            return {
                "claim_id": claim.claim_id,
                "error":    "Claim is not denied (status != 4). Skipping RCA.",
            }

        enriched    = enrich_claim_dict(claim)
        all_carc    = claim.claim_835.carc_codes
        all_rarc    = " ".join(
            sl.pcl_RemarkCodes or "" for sl in claim.claim_835.service_lines
        ).strip()
        carc_ctx    = get_carc_context(all_carc)
        rarc_ctx    = get_rarc_context(all_rarc)
        user_prompt = build_rca_prompt(enriched, carc_ctx, rarc_ctx)

        logger.info("RCA for claim %s (CARC: %s)", claim.claim_id, all_carc)
        t0 = time.time()

        # ── LLM call with Phase 4 fallback ──────────────────────────────
        llm_ok = True
        try:
            api_result = self.llm.call(
                system_prompt=SYSTEM_PROMPT_RCA,
                user_prompt=user_prompt,
                max_tokens=2048,
                temperature=0.05,   # Phase 4: low temp enforced here
            )
            raw_response = api_result.raw_content
            elapsed      = time.time() - t0
            cost_usd     = api_result.cost_usd
        except Exception as exc:
            logger.error("LLM call failed for %s: %s — using rules fallback", claim.claim_id, exc)
            llm_ok   = False
            elapsed  = time.time() - t0
            cost_usd = 0.0

        if not llm_ok:
            # Phase 4: LLM fallback — rules-only
            rv = rules_only_verdict(claim)
            rule_evidence = extract_rule_evidence(claim)
            result = safe_fallback(claim.claim_id, "LLM unavailable")
            result["recoverability"]    = rv.to_dict()
            result["supporting_evidence"] = [e.to_dict() for e in rule_evidence]
            result["_meta"] = {
                "llm_used": False, "latency_s": round(elapsed, 2), "cost_usd": 0.0
            }
            return result

        # Phase 4: validate + repair JSON
        analysis, trustworthy = validate_and_repair(raw_response, claim, claim.claim_id)

        # Phase 3: upgrade supporting_evidence to weighted format
        raw_evidence = analysis.get("supporting_evidence", [])
        weighted_ev  = parse_llm_evidence(raw_evidence, claim)
        analysis["supporting_evidence"] = [e.to_dict() for e in weighted_ev]

        # Phase 1: compute final recoverability score
        rec_block   = analysis.get("recoverability", {})
        llm_conf    = float(rec_block.get("confidence",  0.5))
        llm_verdict = str(rec_block.get("verdict", "needs_review"))

        recov = compute_recoverability(
            claim                = claim,
            historical_paid_rate = historical_paid_rate,
            llm_confidence       = llm_conf,
            llm_verdict          = llm_verdict,
        )
        # Replace / augment recoverability block
        analysis["recoverability"] = {
            **rec_block,
            **recov.to_dict(),   # score_breakdown, confidence_level etc.
        }

        analysis["_meta"] = {
            "llm_used":       True,
            "trustworthy":    trustworthy,
            "input_tokens":   api_result.input_tokens,
            "output_tokens":  api_result.output_tokens,
            "cost_usd":       round(cost_usd, 5),
            "latency_s":      round(elapsed, 2),
        }
        return analysis

    # ──────────────────────────────────────────────────────────────────────
    # Problem 2: Historical Pattern Matching
    # ──────────────────────────────────────────────────────────────────────
    def match_historical_patterns(
        self,
        target:     JoinedClaim,
        historical: List[JoinedClaim],
        top_k:      int = 8,
    ) -> Dict[str, Any]:
        """
        Find similar historical claims using Phase 2 hybrid retrieval
        (FAISS + Jaccard when available, pure Jaccard as fallback).
        """
        # Phase 2: hybrid retrieval
        hybrid_scores = find_similar_claims_hybrid(
            target      = target,
            historical  = historical,
            faiss_index = self._faiss_idx,
            top_k       = top_k,
            min_score   = 0.30,
        )
        paid_rate = compute_paid_rate_hybrid(hybrid_scores)

        procedure_codes = list(_get_procedure_codes(target))
        payer_pattern   = identify_payer_pattern(target.payer_name, procedure_codes, historical)

        logger.info(
            "Pattern match for %s: %d similar claims, paid_rate=%.0f%%, faiss=%s",
            target.claim_id, len(hybrid_scores), paid_rate * 100,
            "yes" if self._faiss_idx and self._faiss_idx.is_ready else "no",
        )

        if not hybrid_scores:
            return {
                "target_claim_id":            target.claim_id,
                "similar_claims_found":       0,
                "historical_context_verdict": "insufficient_data",
                "confidence_adjustment":      0.0,
                "rationale":                  "No sufficiently similar historical claims found.",
                "payer_pattern":              payer_pattern,
                "paid_rate":                  paid_rate,
                "_meta": {"note": "No LLM call — insufficient data"},
            }

        historical_context = format_hybrid_context_for_prompt(hybrid_scores)

        t0 = time.time()
        try:
            user_prompt = build_pattern_prompt(target.to_dict(), historical_context)
            api_result  = self.llm.call(
                system_prompt=SYSTEM_PROMPT_PATTERN,
                user_prompt=user_prompt,
                max_tokens=1024,
            )
            elapsed = time.time() - t0
            # Phase 4: JSON recovery
            from src.utils.hallucination_guard import recover_json
            result = recover_json(api_result.raw_content) or {
                "target_claim_id":            target.claim_id,
                "historical_context_verdict": "needs_review",
                "confidence_adjustment":       0.0,
                "rationale":                  "JSON parse failed",
            }
        except Exception as exc:
            logger.error("Pattern LLM failed for %s: %s", target.claim_id, exc)
            elapsed = time.time() - t0
            result  = {
                "target_claim_id":            target.claim_id,
                "historical_context_verdict": "insufficient_data",
                "confidence_adjustment":       0.0,
                "rationale":                  f"LLM error: {exc}",
            }
            api_result = None

        result["_meta"] = {
            "similar_claims_considered": len(hybrid_scores),
            "raw_paid_rate":             paid_rate,
            "faiss_used":               self._faiss_idx is not None and self._faiss_idx.is_ready,
            "payer_pattern":             payer_pattern,
            "cost_usd":  round(api_result.cost_usd, 5) if api_result else 0.0,
            "latency_s": round(elapsed, 2),
        }
        return result

    # ──────────────────────────────────────────────────────────────────────
    # Problem 3: Clustering & Batch Intelligence
    # ──────────────────────────────────────────────────────────────────────
    def cluster_and_prioritise(self, claims: List[JoinedClaim]) -> Dict[str, Any]:
        """Cluster denied claims and produce executive-level batch summary."""
        denied = [c for c in claims if c.claim_835.is_denied]
        logger.info("Clustering %d denied of %d total claims", len(denied), len(claims))

        if not denied:
            return {
                "total_claims_analysed": len(claims),
                "total_denied_amount":   0.0,
                "clusters":              [],
                "overall_recommendation": "No denied claims found.",
            }

        clusters          = cluster_denied_claims(claims)
        cluster_data      = build_cluster_summary_for_prompt(clusters, denied)
        total_denied      = sum(c.claim_835.pc_ClaimAmount for c in denied)

        t0 = time.time()
        try:
            api_result = self.llm.call(
                system_prompt=SYSTEM_PROMPT_CLUSTER,
                user_prompt=build_cluster_prompt(cluster_data),
                max_tokens=2048,
            )
            elapsed = time.time() - t0
            from src.utils.hallucination_guard import recover_json
            result  = recover_json(api_result.raw_content) or {
                "total_claims_analysed":  len(claims),
                "total_denied_amount":    round(total_denied, 2),
                "clusters":               [cl.to_dict() for cl in clusters],
                "overall_recommendation": "LLM output unreadable; see rules-based clusters.",
            }
            cost = api_result.cost_usd
        except Exception as exc:
            logger.error("Clustering LLM failed: %s", exc)
            elapsed = time.time() - t0
            result  = {
                "total_claims_analysed":  len(claims),
                "total_denied_amount":    round(total_denied, 2),
                "clusters":               [cl.to_dict() for cl in clusters],
                "overall_recommendation": "LLM unavailable; using rules-based clusters.",
                "error": str(exc),
            }
            cost = 0.0

        result["_meta"] = {
            "rules_based_clusters": len(clusters),
            "total_denied_claims":  len(denied),
            "total_denied_amount":  round(total_denied, 2),
            "cost_usd":             round(cost, 5),
            "latency_s":            round(elapsed, 2),
        }
        return result

    # ──────────────────────────────────────────────────────────────────────
    # Full pipeline
    # ──────────────────────────────────────────────────────────────────────
    def run_full_analysis(
        self,
        claims:                  List[JoinedClaim],
        run_per_claim_pattern:   bool = True,
    ) -> Dict[str, Any]:
        """
        Run the complete pipeline (Problems 1–3) on a batch of claims.

        FAISS index is built once at the start if embeddings are available.
        """
        denied = [c for c in claims if c.claim_835.is_denied]
        paid   = [c for c in claims if not c.claim_835.is_denied]

        logger.info(
            "Full pipeline: %d total (%d denied, %d paid)",
            len(claims), len(denied), len(paid),
        )

        # Phase 2: build FAISS index once for all pattern-matching calls
        if self._use_faiss and run_per_claim_pattern:
            self.build_faiss_index(claims)

        # ── Step 1: RCA ───────────────────────────────────────────────────
        # Pre-compute paid rate per claim for Phase 1 scoring
        from src.utils.similarity import find_similar_claims, compute_paid_rate
        rca_results = []
        for claim in denied:
            try:
                # Quick Jaccard paid-rate for recoverability scoring
                quick_scores   = find_similar_claims(claim, claims, top_k=8)
                hist_paid_rate = compute_paid_rate(quick_scores)
                rca = self.analyse_denial(claim, historical_paid_rate=hist_paid_rate)
                rca_results.append(rca)
            except Exception as exc:
                logger.error("RCA failed for %s: %s", claim.claim_id, exc)
                rca_results.append({"claim_id": claim.claim_id, "error": str(exc)})

        # ── Step 2: Pattern matching ──────────────────────────────────────
        pattern_results = []
        if run_per_claim_pattern:
            for claim in denied:
                try:
                    pm = self.match_historical_patterns(claim, claims)
                    pattern_results.append(pm)
                except Exception as exc:
                    logger.error("Pattern failed for %s: %s", claim.claim_id, exc)
                    pattern_results.append({"target_claim_id": claim.claim_id, "error": str(exc)})

        # ── Step 3: Clustering ────────────────────────────────────────────
        try:
            cluster_result = self.cluster_and_prioritise(claims)
        except Exception as exc:
            logger.error("Clustering failed: %s", exc)
            cluster_result = {"error": str(exc)}

        return {
            "summary": {
                "total_claims":       len(claims),
                "denied_claims":      len(denied),
                "paid_claims":        len(paid),
                "total_denied_amount": round(
                    sum(c.claim_835.pc_ClaimAmount for c in denied), 2
                ),
                "faiss_enabled":      self._use_faiss and (
                    self._faiss_idx is not None and self._faiss_idx.is_ready
                ),
                "api_cost_summary":   self.llm.cost_summary(),
            },
            "root_cause_analyses":  rca_results,
            "pattern_analyses":     pattern_results,
            "cluster_intelligence": cluster_result,
        }
