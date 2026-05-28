"""
Recoverability Scoring Engine  (Phase 1)
=========================================
Combines three independent signals into a single 0–1 score:

    recoverability_score =
        0.40 * rule_signal          (deterministic, rules-based)
      + 0.30 * historical_signal    (empirical paid-rate from similar claims)
      + 0.30 * llm_confidence       (model's own stated confidence)

Verdict thresholds (conservative — healthcare prefers safe uncertainty):
    score >= 0.72  → "recoverable"
    score >= 0.55  → "needs_review"
    score <  0.55  → "not_recoverable"

The rules signal is the single most reliable input because it captures
deterministic facts (auth present, truly late, replacement claim, etc.)
that the LLM might hallucinate but arithmetic cannot.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.models import JoinedClaim
from src.utils.claim_parser import (
    is_truly_late_filing,
    enrich_claim_dict,
)
from src.domain_knowledge import CARC_CODES, AUTH_REQUIRED_PROCEDURES

logger = logging.getLogger(__name__)

# ── Scoring weights ──────────────────────────────────────────────────────────
W_RULES    = 0.40
W_HISTORY  = 0.30
W_LLM      = 0.30

assert abs(W_RULES + W_HISTORY + W_LLM - 1.0) < 1e-9, "Weights must sum to 1.0"

# ── Verdict thresholds (conservative) ───────────────────────────────────────
THRESHOLD_RECOVERABLE  = 0.72
THRESHOLD_NEEDS_REVIEW = 0.55   # below this → not_recoverable


@dataclass
class RecoverabilityResult:
    """Full output of the scoring engine."""
    recoverability_score: float
    verdict: str                          # recoverable | needs_review | not_recoverable
    score_breakdown: Dict[str, float]     # rules, history, llm
    rule_signals: Dict[str, Any]          # which rules fired
    confidence_level: str                 # high | medium | low
    explanation: str                      # one-sentence human-readable summary

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recoverability_score": self.recoverability_score,
            "verdict": self.verdict,
            "score_breakdown": self.score_breakdown,
            "rule_signals": self.rule_signals,
            "confidence_level": self.confidence_level,
            "explanation": self.explanation,
        }


# ── Rule signal computation ──────────────────────────────────────────────────

def _compute_rule_signal(claim: JoinedClaim) -> tuple[float, Dict[str, Any]]:
    """
    Deterministically compute a rule-based recoverability signal.

    Returns (signal_0_to_1, fired_rules_dict).

    Each rule that fires contributes positively or negatively to the
    aggregate signal.  Rules are additive with caps so no single rule
    can dominate.
    """
    signals: Dict[str, Any] = {}
    score = 0.5   # neutral baseline

    carc_codes = claim.claim_835.carc_codes
    primary_carc = carc_codes[0] if carc_codes else ""

    # ── Prior auth cross-reference ───────────────────────────────────────────
    has_auth_837 = bool(claim.claim_837.ec_PriorAuthorization)
    has_auth_835 = bool(claim.claim_835.pc_PriorAuthNum)
    signals["has_prior_auth_on_837"] = has_auth_837
    signals["has_prior_auth_on_835"] = has_auth_835

    if primary_carc == "197":
        if has_auth_837:
            # Auth documented but payer still denied → almost certain payer error
            score += 0.40
            signals["auth_payer_error"] = True
        else:
            # No auth at all → genuinely not recoverable without retro auth
            score -= 0.25
            signals["auth_payer_error"] = False

    # ── Timely filing analysis ───────────────────────────────────────────────
    if primary_carc == "29":
        truly_late = is_truly_late_filing(claim)
        delay_code = claim.claim_837.ec_DelayReasonCode
        signals["is_truly_late"] = truly_late
        signals["delay_reason_code"] = delay_code

        if truly_late is False:
            # Not actually late by payer rules → payer error, recoverable
            score += 0.35
        elif truly_late is True and delay_code:
            # Late but valid delay reason → partial recovery possible
            score += 0.10
        elif truly_late is True and not delay_code:
            # Genuinely late, no excuse → low recoverability
            score -= 0.30
        else:
            # Missing dates — can't determine
            score -= 0.05

    # ── Claim frequency (duplicate / replacement) ────────────────────────────
    freq = claim.claim_837.ec_ClaimFrequency
    signals["claim_frequency"] = freq
    if primary_carc in ("18", "97") and freq == "7":
        # Replacement wrongly denied as duplicate → recoverable
        score += 0.35
        signals["replacement_wrongly_denied"] = True
    elif primary_carc in ("18", "97") and freq == "1":
        # Original denied as duplicate → investigate
        score -= 0.05
        signals["replacement_wrongly_denied"] = False

    # ── Missing info (CARC 16/252): highly recoverable if data can be supplied
    if primary_carc in ("16", "252"):
        score += 0.25
        signals["missing_info_recoverable"] = True

    # ── Medical necessity (CARC 50): needs clinical evidence ────────────────
    if primary_carc == "50":
        if has_auth_837:
            score += 0.10   # had auth → shows intent to comply → stronger case
        else:
            score -= 0.10

    # ── Coding error (CARC 4): fix and resubmit ─────────────────────────────
    if primary_carc == "4":
        score += 0.20
        signals["coding_error_fixable"] = True

    # ── Non-covered (CARC 96): rarely recoverable ───────────────────────────
    if primary_carc == "96":
        score -= 0.30
        signals["non_covered_low_recovery"] = True

    # ── CARC domain recoverability hint ─────────────────────────────────────
    carc_info = CARC_CODES.get(primary_carc, ("", "", "low"))
    hint = carc_info[2]
    hint_bonus = {"high": 0.10, "medium": 0.0, "low": -0.10, "none": -0.20}
    score += hint_bonus.get(hint, 0.0)
    signals["carc_recoverability_hint"] = hint

    return round(min(max(score, 0.0), 1.0), 4), signals


# ── Public API ───────────────────────────────────────────────────────────────

def compute_recoverability(
    claim: JoinedClaim,
    historical_paid_rate: float,          # from similarity engine (0–1)
    llm_confidence: float,                # from LLM output (0–1)
    llm_verdict: str = "needs_review",    # LLM's raw verdict
) -> RecoverabilityResult:
    """
    Combine rules, history, and LLM signals into a final recoverability score.

    Args:
        claim:                The denied claim being scored.
        historical_paid_rate: Fraction of similar historical claims that were paid.
                              Pass 0.5 if no history is available.
        llm_confidence:       Confidence value from the LLM's recoverability block (0–1).
        llm_verdict:          The LLM's raw verdict string.

    Returns:
        RecoverabilityResult with score, verdict, and breakdown.
    """
    rule_signal, rule_signals = _compute_rule_signal(claim)

    # Historical signal: paid rate is directly the signal
    history_signal = historical_paid_rate

    # LLM signal: use confidence, but cap at 0.95 to prevent overconfidence
    llm_signal = min(llm_confidence, 0.95)

    # Downweight LLM signal if its verdict conflicts badly with rules
    # (rules are deterministic; LLM can hallucinate)
    if llm_verdict == "recoverable" and rule_signal < 0.35:
        llm_signal *= 0.70   # LLM optimistic but rules say no → dampen
    elif llm_verdict == "not_recoverable" and rule_signal > 0.65:
        llm_signal *= 0.70   # LLM pessimistic but rules say yes → dampen

    combined = (
        W_RULES   * rule_signal
      + W_HISTORY * history_signal
      + W_LLM     * llm_signal
    )
    combined = round(min(max(combined, 0.0), 1.0), 4)

    # ── Verdict ──────────────────────────────────────────────────────────────
    if combined >= THRESHOLD_RECOVERABLE:
        verdict = "recoverable"
    elif combined >= THRESHOLD_NEEDS_REVIEW:
        verdict = "needs_review"
    else:
        verdict = "not_recoverable"

    # ── Confidence level ─────────────────────────────────────────────────────
    # Based on spread / agreement between signals
    signals_list = [rule_signal, history_signal, llm_signal]
    spread = max(signals_list) - min(signals_list)
    if spread < 0.15:
        confidence_level = "high"     # signals agree tightly
    elif spread < 0.30:
        confidence_level = "medium"
    else:
        confidence_level = "low"      # signals disagree → route to review

    # ── Human-readable explanation ────────────────────────────────────────────
    carc = claim.claim_835.carc_codes[0] if claim.claim_835.carc_codes else "?"
    explanation = (
        f"Score {combined:.2f} (rules={rule_signal:.2f}, "
        f"history={history_signal:.2f}, llm={llm_signal:.2f}). "
        f"CARC {carc}. Verdict: {verdict}."
    )

    return RecoverabilityResult(
        recoverability_score=combined,
        verdict=verdict,
        score_breakdown={
            "rules":   round(rule_signal,    4),
            "history": round(history_signal, 4),
            "llm":     round(llm_signal,     4),
        },
        rule_signals=rule_signals,
        confidence_level=confidence_level,
        explanation=explanation,
    )


def rules_only_verdict(claim: JoinedClaim) -> RecoverabilityResult:
    """
    Produce a verdict using rules alone — used when the LLM is unavailable.
    Falls back to needs_review for ambiguous cases.
    """
    rule_signal, rule_signals = _compute_rule_signal(claim)
    # Without LLM and history, be more conservative: raise threshold by 0.10
    if rule_signal >= (THRESHOLD_RECOVERABLE + 0.10):
        verdict = "recoverable"
    elif rule_signal >= (THRESHOLD_NEEDS_REVIEW + 0.05):
        verdict = "needs_review"
    else:
        verdict = "not_recoverable"

    explanation = (
        f"Rules-only verdict (LLM unavailable). Rule signal: {rule_signal:.2f}. "
        f"Conservative threshold applied."
    )

    return RecoverabilityResult(
        recoverability_score=round(rule_signal, 4),
        verdict=verdict,
        score_breakdown={"rules": rule_signal, "history": 0.0, "llm": 0.0},
        rule_signals=rule_signals,
        confidence_level="low",     # always low without LLM
        explanation=explanation,
    )
