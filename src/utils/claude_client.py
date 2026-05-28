"""
Anthropic API client with retry logic, cost tracking, and structured output parsing.
"""

from __future__ import annotations
import json
import time
import logging
from typing import Any, Dict, Optional, Tuple

import anthropic

logger = logging.getLogger(__name__)

# Pricing per 1M tokens (claude-sonnet-4-20250514) – update if model changes
INPUT_COST_PER_1M  = 3.00   # USD
OUTPUT_COST_PER_1M = 15.00  # USD


class APICallResult:
    def __init__(
        self,
        content: str,
        input_tokens: int,
        output_tokens: int,
        model: str,
    ):
        self.raw_content = content
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.model = model
        self.cost_usd = (
            input_tokens / 1_000_000 * INPUT_COST_PER_1M
            + output_tokens / 1_000_000 * OUTPUT_COST_PER_1M
        )

    def parse_json(self) -> Dict[str, Any]:
        """Strip markdown fences and parse JSON from the model response."""
        text = self.raw_content.strip()
        # Strip ```json ... ``` if present
        if text.startswith("```"):
            lines = text.split("\n")
            # remove first and last line if they are fences
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines)
        return json.loads(text)


class ClaudeClient:
    """Thin wrapper around the Anthropic client with retry, logging, and cost tracking."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ):
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._total_cost = 0.0
        self._total_calls = 0

    # ──────────────────────────────────────────────────────────
    def call(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.1,   # low temp for factual medical analysis
    ) -> APICallResult:
        """Make a single completion call with retry logic."""
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                result = APICallResult(
                    content=response.content[0].text,
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    model=self.model,
                )
                self._total_cost += result.cost_usd
                self._total_calls += 1
                logger.debug(
                    "API call #%d | tokens in=%d out=%d | cost=$%.4f",
                    self._total_calls,
                    result.input_tokens,
                    result.output_tokens,
                    result.cost_usd,
                )
                return result

            except anthropic.RateLimitError:
                if attempt < self.max_retries:
                    wait = self.retry_delay * (2 ** (attempt - 1))
                    logger.warning("Rate limit hit; retrying in %.1fs …", wait)
                    time.sleep(wait)
                else:
                    raise
            except anthropic.APIError as e:
                logger.error("API error on attempt %d: %s", attempt, e)
                if attempt == self.max_retries:
                    raise

        raise RuntimeError("All retry attempts exhausted")

    # ──────────────────────────────────────────────────────────
    @property
    def total_cost_usd(self) -> float:
        return self._total_cost

    @property
    def total_calls(self) -> int:
        return self._total_calls

    def cost_summary(self) -> str:
        return (
            f"Total API calls: {self._total_calls} | "
            f"Estimated cost: ${self._total_cost:.4f} USD"
        )
