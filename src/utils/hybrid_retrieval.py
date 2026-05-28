"""
Hybrid Historical Retrieval Engine  (Phase 2)
==============================================
Combines dense semantic retrieval (sentence-transformers + FAISS) with
the existing sparse Jaccard engine.

Pipeline:
    historical claims
            ↓
    embed each claim as a text string
            ↓
    FAISS index (L2 / cosine)
            ↓
    top-K candidates by embedding similarity
            ↓
    Jaccard reranking on those K candidates
            ↓
    final score = 0.6 * embedding_sim + 0.4 * jaccard_sim

Graceful degradation:
  - If sentence-transformers / FAISS are not installed → falls back
    transparently to pure Jaccard (existing behaviour, zero breakage).
  - All existing public API in similarity.py is preserved.
  - Tests written against Jaccard-only paths still pass.

Design note on embedding text:
  We concatenate the most discriminative claim fields into a short
  natural-language sentence.  Payer name is first so the encoder
  puts strong weight on it (matches our Jaccard weight of 0.30).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.models import JoinedClaim
from src.utils.similarity import (
    SimilarityScore,
    compute_similarity,
    find_similar_claims,
    compute_paid_rate,
    _normalise_payer,
    _get_procedure_codes,
    _get_modifiers,
)

logger = logging.getLogger(__name__)

# ── Optional heavy deps ──────────────────────────────────────────────────────
try:
    import numpy as np
    from sentence_transformers import SentenceTransformer
    import faiss
    _EMBEDDING_AVAILABLE = True
    logger.info("sentence-transformers + FAISS available: hybrid retrieval enabled")
except ImportError:
    _EMBEDDING_AVAILABLE = False
    logger.info(
        "sentence-transformers or FAISS not installed. "
        "Falling back to pure Jaccard retrieval (install with: "
        "pip install sentence-transformers faiss-cpu)"
    )

# ── Hybrid blend weight ──────────────────────────────────────────────────────
W_EMBEDDING = 0.60
W_JACCARD   = 0.40
assert abs(W_EMBEDDING + W_JACCARD - 1.0) < 1e-9

# Default FAISS candidate pool before Jaccard reranking
FAISS_CANDIDATES = 20
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"


# ── Claim → embedding text ───────────────────────────────────────────────────

def claim_to_text(claim: JoinedClaim) -> str:
    """
    Convert a claim into a short natural-language text for embedding.

    Field order matches importance: payer > procedure > diagnosis >
    insurance_type > modifiers > CARC > place_of_service.
    """
    payer     = _normalise_payer(claim.payer_name)
    procs     = " ".join(sorted(_get_procedure_codes(claim))) or "unknown_proc"
    diags     = " ".join(claim.claim_837.all_diagnoses) or "unknown_diag"
    ins_type  = claim.insurance_type.lower()
    mods      = " ".join(sorted(_get_modifiers(claim))) or "no_modifier"
    carcs     = " ".join(claim.claim_835.carc_codes) or "no_carc"
    pos_parts = []
    if claim.claim_837.ec_PlaceOfService:
        pos_parts.append(claim.claim_837.ec_PlaceOfService)
    pos = " ".join(pos_parts) or "unknown_pos"

    return (
        f"payer {payer} "
        f"procedure {procs} "
        f"diagnosis {diags} "
        f"insurance {ins_type} "
        f"modifier {mods} "
        f"carc {carcs} "
        f"pos {pos}"
    )


# ── FAISS index wrapper ───────────────────────────────────────────────────────

@dataclass
class ClaimFAISSIndex:
    """
    Thin wrapper around a FAISS flat-L2 index for claim embeddings.

    Usage:
        index = ClaimFAISSIndex()
        index.build(historical_claims)
        candidates = index.search(target_claim, k=20)
    """
    model_name: str = EMBEDDING_MODEL
    _model:  Any = field(default=None, repr=False)
    _index:  Any = field(default=None, repr=False)
    _claims: List[JoinedClaim] = field(default_factory=list, repr=False)
    _built:  bool = False

    def _load_model(self) -> None:
        if self._model is None:
            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)

    def build(self, claims: List[JoinedClaim]) -> None:
        """Encode all claims and populate the FAISS index."""
        if not _EMBEDDING_AVAILABLE:
            logger.warning("Embedding unavailable — FAISS index not built")
            return

        self._load_model()
        self._claims = claims
        texts = [claim_to_text(c) for c in claims]
        logger.info("Encoding %d claims for FAISS index …", len(texts))
        embeddings = self._model.encode(texts, show_progress_bar=False,
                                        normalize_embeddings=True)
        dim = embeddings.shape[1]
        # Inner-product on L2-normalised vectors == cosine similarity
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(embeddings.astype("float32"))
        self._built = True
        logger.info("FAISS index built: %d vectors, dim=%d", len(claims), dim)

    def search(
        self,
        target: JoinedClaim,
        k: int = FAISS_CANDIDATES,
    ) -> List[Tuple[JoinedClaim, float]]:
        """
        Return up to k (claim, cosine_similarity) pairs for the target.
        Excludes the target claim itself.
        """
        if not self._built or not _EMBEDDING_AVAILABLE:
            return []

        self._load_model()
        text = claim_to_text(target)
        vec  = self._model.encode([text], normalize_embeddings=True)
        scores, indices = self._index.search(vec.astype("float32"), k + 1)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._claims):
                continue
            candidate = self._claims[idx]
            if candidate.claim_id == target.claim_id:
                continue
            results.append((candidate, float(score)))

        return results[:k]

    @property
    def is_ready(self) -> bool:
        return self._built


# ── Hybrid similarity score ───────────────────────────────────────────────────

@dataclass
class HybridSimilarityScore:
    """Extended score that carries both embedding and Jaccard sub-scores."""
    claim_id:         str
    hybrid_score:     float                # 0.6*embed + 0.4*jaccard
    embedding_score:  float
    jaccard_score:    float
    jaccard_breakdown: Dict[str, float]
    is_paid:          bool
    claim_amount:     float
    insurance_type:   str
    carc_codes:       List[str]
    payer:            str

    @property
    def overall(self) -> float:
        """Alias so downstream code that uses .overall still works."""
        return self.hybrid_score


def find_similar_claims_hybrid(
    target:     JoinedClaim,
    historical: List[JoinedClaim],
    faiss_index: Optional[ClaimFAISSIndex] = None,
    top_k:      int  = 10,
    min_score:  float = 0.30,
) -> List[HybridSimilarityScore]:
    """
    Retrieve the most similar historical claims using the hybrid pipeline.

    If FAISS is available and the index is built:
        1. FAISS retrieves FAISS_CANDIDATES candidates by embedding cosine sim.
        2. Jaccard reranks those candidates.
        3. Hybrid score = 0.6*embed + 0.4*jaccard.

    If FAISS is unavailable (or index not built):
        Falls back to pure Jaccard on all historical claims.
    """
    use_faiss = (
        faiss_index is not None
        and faiss_index.is_ready
        and _EMBEDDING_AVAILABLE
    )

    if use_faiss:
        # Step 1: FAISS candidates
        faiss_hits = faiss_index.search(target, k=FAISS_CANDIDATES)
        candidates_with_embed = faiss_hits
    else:
        # Fallback: treat all historical claims as candidates with embed=0.5
        candidates_with_embed = [
            (h, 0.5)
            for h in historical
            if h.claim_id != target.claim_id
        ]

    # Step 2: Jaccard reranking on candidates
    results: List[HybridSimilarityScore] = []
    for candidate, embed_sim in candidates_with_embed:
        jaccard_score_obj = compute_similarity(target, candidate)
        j_score = jaccard_score_obj.overall

        if use_faiss:
            hybrid = W_EMBEDDING * embed_sim + W_JACCARD * j_score
        else:
            hybrid = j_score   # pure Jaccard in fallback mode

        hybrid = round(min(max(hybrid, 0.0), 1.0), 4)

        if hybrid < min_score:
            continue

        results.append(HybridSimilarityScore(
            claim_id          = candidate.claim_id,
            hybrid_score      = hybrid,
            embedding_score   = round(embed_sim, 4),
            jaccard_score     = round(j_score, 4),
            jaccard_breakdown = jaccard_score_obj.breakdown,
            is_paid           = candidate.claim_835.pc_ClaimPaid > 0,
            claim_amount      = candidate.claim_835.pc_ClaimAmount,
            insurance_type    = candidate.insurance_type,
            carc_codes        = candidate.claim_835.carc_codes,
            payer             = candidate.payer_name,
        ))

    results.sort(key=lambda s: s.hybrid_score, reverse=True)
    return results[:top_k]


def compute_paid_rate_hybrid(scores: List[HybridSimilarityScore]) -> float:
    """Paid rate from hybrid scores (mirrors similarity.compute_paid_rate)."""
    if not scores:
        return 0.5   # neutral prior when no history
    paid = sum(1 for s in scores if s.is_paid)
    return round(paid / len(scores), 3)


def format_hybrid_context_for_prompt(
    scores: List[HybridSimilarityScore],
) -> List[Dict[str, Any]]:
    """Serialise hybrid scores for inclusion in the LLM prompt."""
    result = []
    for s in scores:
        result.append({
            "claim_id":          s.claim_id,
            "hybrid_score":      s.hybrid_score,
            "embedding_score":   s.embedding_score,
            "jaccard_score":     s.jaccard_score,
            "status":            "paid" if s.is_paid else "denied",
            "amount":            s.claim_amount,
            "insurance_type":    s.insurance_type,
            "carc_codes":        s.carc_codes,
            "payer":             s.payer,
        })
    return result
