"""
explainer.py — Optional LLM-assisted narrative generator (Stage B).

Generates a one-paragraph, analyst-readable explanation for each flagged
account using ONLY the structured evidence already computed by detector.py.

CRITICAL BOUNDARY:
- The LLM never sees raw CSV transactions.
- The LLM never computes sums, counts, thresholds, or rolling windows.
- The LLM never decides or changes whether an account is flagged.
- If the API key is missing or Groq fails, deterministic detection still works.
"""

import json
import logging
import os
from dataclasses import dataclass
from typing import Callable, List, Optional

import requests
from dotenv import load_dotenv

from detector import StructuringEvidence

logger = logging.getLogger(__name__)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_TIMEOUT_SECONDS = 15
DEFAULT_MAX_TOKENS = 1024
PLACEHOLDER_KEY = "your_groq_api_key_here"


@dataclass
class ExplanationResult:
    """Result of generating an analyst explanation for one flagged pattern."""

    account_id: str
    explanation: Optional[str]
    error: Optional[str] = None


def get_groq_api_key() -> Optional[str]:
    """Load GROQ_API_KEY from .env or environment variables.

    Returns None if the key is missing, empty, or still the example placeholder.
    """
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key or api_key == PLACEHOLDER_KEY:
        return None
    return api_key


def build_messages(evidence: StructuringEvidence) -> List[dict]:
    """Build chat messages containing ONLY deterministic evidence from Stage A."""
    system_prompt = (
        "You are a financial-crime compliance assistant. "
        "Your job is to write ONE concise, analyst-readable paragraph summarizing "
        "a pre-computed structuring alert.\n\n"
        "Strict rules:\n"
        "1. Use ONLY the facts in the provided JSON evidence. Do not invent facts.\n"
        "2. Do NOT recalculate totals, counts, time windows, or thresholds.\n"
        "3. Do NOT decide or question whether the account should be flagged.\n"
        "4. Clearly state that this flag indicates suspicious activity for "
        "analyst review, not proof of financial crime."
    )

    evidence_json = json.dumps(evidence.to_dict(), indent=2)
    user_prompt = (
        "Summarize the following pre-computed structuring evidence in one "
        "short paragraph for a compliance analyst:\n\n"
        f"{evidence_json}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def explain_evidence(
    evidence: StructuringEvidence,
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    post_fn: Callable = requests.post,
) -> ExplanationResult:
    """Request a one-paragraph explanation for a single StructuringEvidence.

    Never raises on network, HTTP, rate-limit, or parsing errors; instead
    returns an ExplanationResult with explanation=None and a clear error.
    """
    key = api_key if api_key is not None else get_groq_api_key()
    if not key or key == PLACEHOLDER_KEY:
        return ExplanationResult(
            account_id=evidence.account_id,
            explanation=None,
            error="GROQ_API_KEY is not configured. Set it in .env or environment variables.",
        )

    payload = {
        "model": model,
        "messages": build_messages(evidence),
        "temperature": 0.2,
        "max_tokens": DEFAULT_MAX_TOKENS,
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    try:
        response = post_fn(
            GROQ_API_URL,
            headers=headers,
            json=payload,
            timeout=timeout,
        )
    except requests.Timeout:
        return ExplanationResult(
            account_id=evidence.account_id,
            explanation=None,
            error=f"Groq API request timed out after {timeout}s.",
        )
    except requests.RequestException as exc:
        return ExplanationResult(
            account_id=evidence.account_id,
            explanation=None,
            error=f"Groq API request failed: {exc}",
        )

    if response.status_code == 429:
        return ExplanationResult(
            account_id=evidence.account_id,
            explanation=None,
            error="Groq API rate limit reached (HTTP 429). Try again later.",
        )

    if response.status_code != 200:
        return ExplanationResult(
            account_id=evidence.account_id,
            explanation=None,
            error=f"Groq API returned HTTP {response.status_code}.",
        )

    try:
        data = response.json()
        choice = data["choices"][0]
        message = choice["message"]
        content = message.get("content")
        reasoning = message.get("reasoning")
        finish_reason = choice.get("finish_reason")
    except (ValueError, KeyError, IndexError, TypeError):
        logger.warning(
            "Groq API returned invalid JSON structure for account=%s",
            evidence.account_id,
        )
        return ExplanationResult(
            account_id=evidence.account_id,
            explanation=None,
            error="Groq API returned an invalid or unexpected response format.",
        )

    usage = data.get("usage") or {}
    logger.debug(
        "Groq response account=%s model=%s finish_reason=%s content_len=%d reasoning_len=%d completion_tokens=%s",
        evidence.account_id,
        model,
        finish_reason,
        len(content) if isinstance(content, str) else 0,
        len(reasoning) if isinstance(reasoning, str) else 0,
        usage.get("completion_tokens"),
    )

    if not isinstance(content, str) or not content.strip():
        if finish_reason == "length":
            logger.warning(
                "Groq API exhausted max_tokens=%d before producing content for account=%s (reasoning_len=%d)",
                DEFAULT_MAX_TOKENS,
                evidence.account_id,
                len(reasoning) if isinstance(reasoning, str) else 0,
            )
            return ExplanationResult(
                account_id=evidence.account_id,
                explanation=None,
                error=(
                    f"Groq API returned an empty explanation "
                    f"(finish_reason='length'; reasoning exhausted max_tokens={DEFAULT_MAX_TOKENS})."
                ),
            )
        return ExplanationResult(
            account_id=evidence.account_id,
            explanation=None,
            error="Groq API returned an empty explanation.",
        )

    if finish_reason == "length":
        logger.warning(
            "Groq API explanation truncated at max_tokens=%d for account=%s",
            DEFAULT_MAX_TOKENS,
            evidence.account_id,
        )

    return ExplanationResult(
        account_id=evidence.account_id,
        explanation=" ".join(content.strip().split()),
        error=None,
    )


def explain_all(
    evidence_list: List[StructuringEvidence],
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    post_fn: Callable = requests.post,
) -> List[ExplanationResult]:
    """Generate explanations for all flagged patterns.

    Only called for accounts already flagged by detector.py.
    If the API key is missing or a 429 rate limit is hit, skips remaining
    API calls cleanly instead of retrying endlessly.
    """
    if not evidence_list:
        return []

    key = api_key if api_key is not None else get_groq_api_key()
    if not key or key == PLACEHOLDER_KEY:
        msg = "GROQ_API_KEY is not configured. Set it in .env or environment variables."
        return [
            ExplanationResult(account_id=ev.account_id, explanation=None, error=msg)
            for ev in evidence_list
        ]

    results: List[ExplanationResult] = []
    rate_limited = False

    for ev in evidence_list:
        if rate_limited:
            results.append(
                ExplanationResult(
                    account_id=ev.account_id,
                    explanation=None,
                    error="Skipped after Groq API rate limit (HTTP 429).",
                )
            )
            continue

        result = explain_evidence(
            ev,
            api_key=key,
            model=model,
            timeout=timeout,
            post_fn=post_fn,
        )
        results.append(result)

        if result.error and "HTTP 429" in result.error:
            rate_limited = True

    return results
