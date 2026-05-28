# Gabeo AI — Claim Denial Analysis System

An AI-powered system that automates healthcare claim denial analysis using Claude (Anthropic). Solves three interconnected problems: root cause analysis per claim, historical pattern matching, and batch clustering for billing team prioritisation.

---

## Quick Start

```bash
git clone <your-repo> && cd gabeo_ai
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...

python main.py --mode full          # full pipeline on built-in 42-claim dataset
python main.py --mode single --claim-file data/sample_claims/claim_a.json
python main.py --mode cluster
python main.py --mode generate
python main.py --mode full --skip-patterns   # lower cost
```

**Python 3.10+** required. Core dependency: `anthropic`. Optional: `sentence-transformers faiss-cpu` for hybrid retrieval.

---

## Architecture

```
EDI 835 (Remittance)  +  EDI 837 (Claim Submission)
                        |
                    Join Layer
              pc_ClaimID = ec_ClaimNo
                        |
                  Rules Engine
        (timely filing, auth, frequency, enrichment)
                        |
              Evidence Extraction          [Phase 3]
        (weighted field-level evidence)
                        |
               FAISS Retrieval             [Phase 2]
        (sentence-transformer embeddings)
                        |
              Jaccard Reranking            [Phase 2]
        (hybrid = 0.6 x embed + 0.4 x jaccard)
                        |
            Claude RCA (Temp=0.05)        [Phase 4 guard]
        (JSON schema validation + rules overrides)
                        |
          Recoverability Scoring Engine   [Phase 1]
        (0.4 x rules + 0.3 x history + 0.3 x llm)
                        |
           Cluster Intelligence
        (CARC x payer x insurance_type)
                        |
          Structured JSON Output + Evaluation [Phase 5]
```

---

## Recoverability Scoring (Phase 1)

Three-signal composite score replaces the single LLM verdict:

```
recoverability_score =
    0.40 x rule_signal          (deterministic, cannot hallucinate)
  + 0.30 x historical_paid_rate (empirical from similar historical claims)
  + 0.30 x llm_confidence       (model confidence, capped at 0.95)
```

**Verdict thresholds** (conservative — healthcare prefers safe uncertainty):

| Score | Verdict |
|-------|---------|
| >= 0.72 | `recoverable` |
| >= 0.55 | `needs_review` |
| < 0.55  | `not_recoverable` |

LLM signal is dampened (x0.70) when it conflicts strongly with deterministic rules.

**Output:**
```json
{
  "recoverability_score": 0.81,
  "verdict": "recoverable",
  "score_breakdown": { "rules": 0.90, "history": 0.75, "llm": 0.80 },
  "confidence_level": "high"
}
```

---

## Hybrid Retrieval (Phase 2)

When `sentence-transformers` and `faiss-cpu` are installed:

- **Stage 1 (FAISS):** Each claim encoded as natural-language text. Model: `all-MiniLM-L6-v2`. Returns top-20 candidates by cosine similarity.
- **Stage 2 (Jaccard reranking):** 7-dimension weighted Jaccard on the 20 candidates.
- **Final score:** `0.6 x embedding_sim + 0.4 x jaccard_sim`

Without `sentence-transformers`: silently falls back to pure Jaccard. Existing tests pass unchanged.

---

## Evidence Weighting (Phase 3)

Every evidence item carries field, value, importance weight, and reason. Sorted descending by weight:

```json
{
  "field":  "ec_PriorAuthorization",
  "value":  "AUTH-998877",
  "weight": 0.95,
  "reason": "Authorization exists despite CARC 197 — payer system error"
}
```

---

## Hallucination Prevention (Phase 4)

Seven safeguards between LLM output and the final result:

| # | Safeguard | Detail |
|---|-----------|--------|
| 1 | JSON schema validation | Required keys + type checks; fills safe defaults |
| 2 | Rules-first overrides | Deterministic rules veto LLM verdict |
| 3 | Confidence thresholds | LLM conf < 0.45 forces `needs_review` |
| 4 | LLM fallback mode | Rules-only output if LLM unavailable |
| 5 | Evidence grounding | Evidence field names cross-checked against claim |
| 6 | Low temperature | RCA calls use `temperature=0.05` |
| 7 | JSON recovery | 4-stage repair before giving up |

**Safe fallback** (always emitted if all else fails):
```json
{ "verdict": "needs_review", "reason": "insufficient confidence" }
```

**Deterministic overrides:**
- CARC 197 + auth in 837 → always `recoverable`
- CARC 29 + not truly late by payer rules → always `recoverable`
- Frequency = 7 + CARC 18/97 → always `recoverable`

---

## Evaluation (Phase 5)

Full metrics printed after every `--mode full` run:

| Metric | Target |
|--------|--------|
| RCA Accuracy | >= 85% |
| Precision | >= 80% |
| Recall | >= 80% |
| Avg Latency | ~2s/claim |
| Cost / Claim | ~$0.005 |

Confidence calibration (high/medium/low buckets) verifies accuracy increases with confidence.

---

## Project Structure

```
gabeo_ai/
├── main.py
├── requirements.txt
├── src/
│   ├── models.py                  # EDI dataclasses
│   ├── domain_knowledge.py        # CARC/RARC, filing limits
│   ├── pipeline.py                # Orchestrator (all phases integrated)
│   ├── data_generator.py          # 42-claim synthetic dataset
│   ├── evaluation.py              # Metrics: accuracy, P/R/F1, cost
│   ├── prompts/
│   │   └── claim_analysis_prompts.py
│   └── utils/
│       ├── claude_client.py       # API wrapper + cost tracking
│       ├── claim_parser.py        # Parser + enrichment
│       ├── similarity.py          # Weighted Jaccard (7 dims)
│       ├── hybrid_retrieval.py    # Phase 2: FAISS + Jaccard
│       ├── recoverability.py      # Phase 1: scoring engine
│       ├── evidence.py            # Phase 3: weighted evidence
│       ├── hallucination_guard.py # Phase 4: validation + fallback
│       └── clustering.py          # Denial clustering
├── tests/
│   └── test_pipeline.py           # 63+ tests (stdlib unittest)
└── data/synthetic/claims_dataset.json
```

---

## Production Considerations

**Cost:** Full pipeline on 42 claims ~$0.20–$0.40. Use `--skip-patterns` for 60% reduction.

**Latency:** Rules: <1ms. RCA LLM: 1–3s. FAISS: <5ms. Total: ~2–4s per claim.

**Failure handling:** LLM failures → rules-only fallback. JSON failures → 4-stage repair → safe fallback. Batch never stops for one bad claim.

**Scaling path:** Current sequential calls → Anthropic batch API for 50-100x throughput at 50% cost.

---

## Known Limitations

1. No real payer policy database — constants approximate actual payer rules
2. CARC recovery rates are industry averages — need per-payer calibration from real outcome data
3. Single-CARC clustering — multi-label would capture complex denial combinations
4. No secondary claim timely filing — filing clock restarts from primary EOB for secondary claims
5. Similarity weights are expert-defined — ML-learned weights would improve results

---

## Running Tests

```bash
python tests/test_pipeline.py      # no API key required
```

63 tests, 0 failures.
