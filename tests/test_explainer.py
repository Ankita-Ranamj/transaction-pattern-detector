"""
Unit tests for the LLM-assisted explainer (explainer.py) using mocked API calls.

No real API key or network access is required.
"""

import json
from datetime import datetime, timedelta
from decimal import Decimal
from unittest.mock import MagicMock

import requests

from detector import StructuringEvidence
from explainer import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    build_messages,
    explain_all,
    explain_evidence,
)
from main import main


def make_sample_evidence(account_id: str = "ACC-1001") -> StructuringEvidence:
    """Create a deterministic StructuringEvidence object for tests."""
    start = datetime(2026, 1, 6, 8, 0, 0)
    end = start + timedelta(hours=9)
    return StructuringEvidence(
        account_id=account_id,
        flag_type="STRUCTURING",
        transaction_ids=["T1000", "T1001", "T1002", "T1003"],
        transaction_amounts=[
            Decimal("14800"),
            Decimal("13200"),
            Decimal("12900"),
            Decimal("11600"),
        ],
        transaction_count=4,
        combined_amount=Decimal("52500"),
        reporting_threshold=Decimal("50000"),
        window_hours=72,
        window_start=start,
        window_end=end,
        actual_window_duration_hours=9.0,
    )


def test_build_messages_contains_only_evidence_and_guardrails():
    """Prompt includes only computed evidence and forbids LLM recalculation."""
    ev = make_sample_evidence()
    messages = build_messages(ev)

    assert len(messages) == 2
    system_msg = messages[0]["content"]
    user_msg = messages[1]["content"]

    assert "Do NOT recalculate" in system_msg
    assert "not proof of financial crime" in system_msg
    assert "ACC-1001" in user_msg
    assert "T1000" in user_msg
    assert "52500" in user_msg
    # Raw CSV headers/fields not in evidence must not appear
    assert "counterparty" not in user_msg
    assert "channel" not in user_msg


def test_explain_evidence_success_with_mock():
    """Successful Groq response returns cleaned one-paragraph explanation."""
    ev = make_sample_evidence()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": (
                        "Account ACC-1001 had four credits totaling 52500 "
                        "within 9.0 hours, exceeding the 50000 threshold. "
                        "This is suspicious activity for review, not proof of crime."
                    )
                }
            }
        ]
    }
    mock_post = MagicMock(return_value=mock_response)

    result = explain_evidence(ev, api_key="test-key", post_fn=mock_post)

    assert result.account_id == "ACC-1001"
    assert result.error is None
    assert "ACC-1001" in result.explanation
    mock_post.assert_called_once()
    sent_payload = mock_post.call_args.kwargs["json"]
    assert sent_payload["model"] == DEFAULT_MODEL
    assert sent_payload["max_tokens"] == DEFAULT_MAX_TOKENS


def test_explain_evidence_handles_empty_content_on_length_finish_reason(caplog):
    """Reasoning model exhausting max_tokens returns a clear length error and never logs key."""
    ev = make_sample_evidence()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning": "Thinking through the JSON fields...",
                },
            }
        ],
        "usage": {"completion_tokens": 250},
    }
    mock_post = MagicMock(return_value=mock_response)

    with caplog.at_level("DEBUG", logger="explainer"):
        result = explain_evidence(ev, api_key="secret-test-key-123", post_fn=mock_post)

    assert result.explanation is None
    assert "finish_reason='length'" in result.error
    assert "secret-test-key-123" not in caplog.text
    assert "finish_reason=length" in caplog.text


def test_explain_evidence_missing_api_key_does_not_call_api(monkeypatch):
    """Missing or placeholder API key returns a clear error without calling API."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    ev = make_sample_evidence()
    mock_post = MagicMock()

    result = explain_evidence(ev, api_key="", post_fn=mock_post)

    assert result.explanation is None
    assert "GROQ_API_KEY is not configured" in result.error
    mock_post.assert_not_called()


def test_explain_evidence_handles_timeout():
    """Network timeout returns a graceful error instead of crashing."""
    ev = make_sample_evidence()
    mock_post = MagicMock(side_effect=requests.Timeout("timed out"))

    result = explain_evidence(ev, api_key="test-key", timeout=5, post_fn=mock_post)

    assert result.explanation is None
    assert "timed out after 5s" in result.error


def test_explain_evidence_handles_rate_limit_429():
    """HTTP 429 rate limit is reported cleanly without retrying."""
    ev = make_sample_evidence()
    mock_response = MagicMock()
    mock_response.status_code = 429
    mock_post = MagicMock(return_value=mock_response)

    result = explain_evidence(ev, api_key="test-key", post_fn=mock_post)

    assert result.explanation is None
    assert "HTTP 429" in result.error
    mock_post.assert_called_once()


def test_explain_evidence_handles_invalid_json_response():
    """Malformed JSON or missing choices returns a graceful error."""
    ev = make_sample_evidence()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"unexpected": "shape"}
    mock_post = MagicMock(return_value=mock_response)

    result = explain_evidence(ev, api_key="test-key", post_fn=mock_post)

    assert result.explanation is None
    assert "invalid or unexpected response format" in result.error


def test_explain_all_stops_calling_api_after_429():
    """When Groq returns 429, explain_all skips remaining patterns instead of retrying."""
    ev1 = make_sample_evidence("ACC-1001")
    ev2 = make_sample_evidence("ACC-1002")

    mock_response = MagicMock()
    mock_response.status_code = 429
    mock_post = MagicMock(return_value=mock_response)

    results = explain_all([ev1, ev2], api_key="test-key", post_fn=mock_post)

    assert len(results) == 2
    assert "HTTP 429" in results[0].error
    assert "Skipped after Groq API rate limit" in results[1].error
    mock_post.assert_called_once()


def test_cli_explain_flag_works_when_api_key_missing(monkeypatch, capsys):
    """Running main(['--explain']) without an API key still prints deterministic results."""
    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key_here")

    exit_code = main(["--explain"])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Flagged accounts: 6" in captured.out
    assert "ACC-1001 [STRUCTURING]" in captured.out
    assert "Explanation unavailable" in captured.out


def test_cli_json_explain_includes_explanations_without_altering_flags(monkeypatch, capsys):
    """Running main(['--json', '--explain']) preserves all deterministic fields."""
    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key_here")

    exit_code = main(["--json", "--explain"])

    assert exit_code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["summary"]["flagged_account_count"] == 6
    assert len(data["flagged_patterns"]) == 6
    assert data["flagged_patterns"][0]["explanation"] is None
    assert "GROQ_API_KEY is not configured" in data["flagged_patterns"][0]["explanation_error"]
