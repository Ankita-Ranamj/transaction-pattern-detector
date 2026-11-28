"""
Unit tests for the deterministic structuring detector (detector.py).

Each test uses small, controlled, self-contained inputs so the test suite
is independent of the supplied transactions.csv and always produces the
same deterministic results.
"""

from datetime import datetime, timedelta
from decimal import Decimal

import pytest

from detector import (
    DetectionConfig,
    Transaction,
    detect_structuring,
    validate_config,
)


def make_config(
    threshold: str = "50000",
    window_hours: int = 72,
    min_count: int = 3,
) -> DetectionConfig:
    """Create a DetectionConfig for tests."""
    return DetectionConfig(
        reporting_threshold=Decimal(threshold),
        rolling_window_hours=window_hours,
        min_transaction_count=min_count,
    )


def make_txn(
    txn_id: str,
    account_id: str = "ACC-TEST",
    amount: str = "20000",
    direction: str = "credit",
    timestamp: datetime = datetime(2026, 1, 10, 12, 0, 0),
    counterparty: str = "CP-100",
    channel: str = "NEFT",
) -> Transaction:
    """Create a Transaction with sensible defaults for tests."""
    return Transaction(
        txn_id=txn_id,
        account_id=account_id,
        counterparty=counterparty,
        amount=Decimal(amount),
        direction=direction,
        timestamp=timestamp,
        channel=channel,
    )


# ---------------------------------------------------------------------------
# Required core and boundary tests
# ---------------------------------------------------------------------------

def test_valid_structuring_pattern_is_flagged():
    """A classic structuring pattern (3+ credits, each < 50k, sum > 50k within 72h)
    must be flagged with exact evidence.

    Why this matters:
    Verifies the baseline detection path and confirms that all evidence fields
    (transaction IDs, amounts, count, combined amount, and timestamps) match
    the input transactions.
    """
    config = make_config()
    base = datetime(2026, 1, 6, 8, 0, 0)
    txns = [
        make_txn("T1", amount="18000", timestamp=base),
        make_txn("T2", amount="17500", timestamp=base + timedelta(hours=12)),
        make_txn("T3", amount="16800", timestamp=base + timedelta(hours=24)),
    ]

    results = detect_structuring(txns, config)

    assert len(results) == 1
    ev = results[0]
    assert ev.account_id == "ACC-TEST"
    assert ev.flag_type == "STRUCTURING"
    assert ev.transaction_ids == ["T1", "T2", "T3"]
    assert ev.transaction_amounts == [
        Decimal("18000"),
        Decimal("17500"),
        Decimal("16800"),
    ]
    assert ev.transaction_count == 3
    assert ev.combined_amount == Decimal("52300")
    assert ev.reporting_threshold == Decimal("50000")
    assert ev.window_hours == 72
    assert ev.window_start == base
    assert ev.window_end == base + timedelta(hours=24)
    assert ev.actual_window_duration_hours == 24.0


def test_combined_amount_equal_to_threshold_not_flagged():
    """Transactions summing to *exactly* the reporting threshold (50,000)
    must NOT be flagged.

    Why this matters:
    The rule requires the combined amount to be *strictly greater than* the
    threshold (> 50,000). Using >= by mistake would create false positives
    for boundary sums.
    """
    config = make_config()
    base = datetime(2026, 1, 6, 8, 0, 0)
    txns = [
        make_txn("T1", amount="20000", timestamp=base),
        make_txn("T2", amount="15000", timestamp=base + timedelta(hours=5)),
        make_txn("T3", amount="15000", timestamp=base + timedelta(hours=10)),
    ]

    results = detect_structuring(txns, config)
    assert results == []


def test_individual_transaction_equal_to_threshold_excluded():
    """Individual transactions equal to the reporting threshold (50,000)
    are not below the threshold and must be excluded from structuring.

    Why this matters:
    Structuring specifically means breaking a large transfer into *smaller*
    deposits below the reporting threshold. A deposit of 50,000 already hits
    the reporting threshold on its own and must not be counted as a
    structuring leg (matching near-miss ACC-2001 in the dataset).
    """
    config = make_config()
    base = datetime(2026, 2, 20, 8, 0, 0)
    txns = [
        make_txn("T1", amount="50000.0", timestamp=base),
        make_txn("T2", amount="50000.0", timestamp=base + timedelta(hours=11)),
        make_txn("T3", amount="50000.0", timestamp=base + timedelta(hours=22)),
    ]

    results = detect_structuring(txns, config)
    assert results == []


def test_fewer_than_minimum_transaction_count_not_flagged():
    """Two credits summing above 50,000 must NOT be flagged when min_count is 3.

    Why this matters:
    Enforces the minimum transaction count condition so that two normal
    transfers (matching near-miss ACC-3012 in the dataset) are not
    misclassified as structuring.
    """
    config = make_config(min_count=3)
    base = datetime(2026, 1, 23, 8, 0, 0)
    txns = [
        make_txn("T1", amount="28000", timestamp=base),
        make_txn("T2", amount="27000", timestamp=base + timedelta(hours=4)),
    ]

    results = detect_structuring(txns, config)
    assert results == []


def test_debit_transactions_are_ignored():
    """Debit transactions must not qualify for structuring detection, even if
    they are below the threshold and sum above it within 72 hours.

    Why this matters:
    Structuring applies to deposits (credits) into the monitored account.
    Counting debits would flag normal outgoing payments (matching near-miss
    ACC-3013 in the dataset).
    """
    config = make_config()
    base = datetime(2026, 1, 30, 8, 0, 0)
    txns = [
        make_txn("T1", amount="20000", direction="debit", timestamp=base),
        make_txn("T2", amount="20000", direction="debit", timestamp=base + timedelta(hours=6)),
        make_txn("T3", amount="20000", direction="debit", timestamp=base + timedelta(hours=12)),
    ]

    results = detect_structuring(txns, config)
    assert results == []


def test_transaction_exactly_at_rolling_window_boundary_included():
    """A transaction occurring *exactly* 72 hours after the anchor transaction
    must be included in the window (inclusive <= boundary).

    Why this edge case was selected:
    I chose the exact 72-hour boundary as an edge case because the detector
    must apply the configured rolling window consistently. A transaction
    occurring exactly 72 hours after the starting transaction should be
    included under the chosen inclusive boundary rule, while one occurring
    even slightly later should be excluded. This helps prevent off-by-one
    and comparison errors.
    """
    config = make_config(window_hours=72)
    base = datetime(2026, 2, 1, 8, 0, 0)
    txns = [
        make_txn("T1", amount="18000", timestamp=base),
        make_txn("T2", amount="18000", timestamp=base + timedelta(hours=36)),
        make_txn("T3", amount="18000", timestamp=base + timedelta(hours=72)),
    ]

    results = detect_structuring(txns, config)

    assert len(results) == 1
    assert results[0].transaction_ids == ["T1", "T2", "T3"]
    assert results[0].actual_window_duration_hours == 72.0


def test_transaction_just_outside_rolling_window_boundary_excluded():
    """A transaction occurring 72 hours and 1 minute after the anchor must NOT
    be included in that anchor's window.

    Why this matters:
    Tests that the rolling window is evaluated on exact timestamps rather than
    calendar days, and that transactions even slightly outside the window are
    excluded (matching near-miss ACC-2002 in the dataset).
    """
    config = make_config(window_hours=72)
    base = datetime(2026, 2, 28, 8, 0, 0)
    txns = [
        make_txn("T1", amount="14000", timestamp=base),
        make_txn("T2", amount="13500", timestamp=base + timedelta(hours=30)),
        make_txn("T3", amount="13200", timestamp=base + timedelta(hours=55)),
        make_txn("T4", amount="14200", timestamp=base + timedelta(hours=72, minutes=1)),
    ]

    results = detect_structuring(txns, config)
    assert results == []


def test_multiple_accounts_evaluated_independently():
    """Transactions from different accounts must never be combined into a
    single structuring pattern.

    Why this matters:
    Each account is monitored separately. Two accounts each making two small
    deposits within 72 hours must not be merged into a 4-transaction flag.
    """
    config = make_config()
    base = datetime(2026, 1, 15, 9, 0, 0)
    txns = [
        # Account A: 2 credits (sum 36k, < min_count 3)
        make_txn("TA1", account_id="ACC-A", amount="18000", timestamp=base),
        make_txn("TA2", account_id="ACC-A", amount="18000", timestamp=base + timedelta(hours=2)),
        # Account B: 2 credits (sum 36k, < min_count 3)
        make_txn("TB1", account_id="ACC-B", amount="18000", timestamp=base + timedelta(hours=4)),
        make_txn("TB2", account_id="ACC-B", amount="18000", timestamp=base + timedelta(hours=6)),
    ]

    results = detect_structuring(txns, config)
    assert results == []


# ---------------------------------------------------------------------------
# Additional robustness checks
# ---------------------------------------------------------------------------

def test_unsorted_input_transactions_are_handled_deterministically():
    """Transactions provided out of chronological order must still be sorted
    by timestamp and produce the exact same evidence.
    """
    config = make_config()
    base = datetime(2026, 3, 1, 10, 0, 0)
    txns = [
        make_txn("T3", amount="18000", timestamp=base + timedelta(hours=20)),
        make_txn("T1", amount="18000", timestamp=base),
        make_txn("T2", amount="18000", timestamp=base + timedelta(hours=10)),
    ]

    results = detect_structuring(txns, config)

    assert len(results) == 1
    assert results[0].transaction_ids == ["T1", "T2", "T3"]


def test_validate_config_rejects_missing_key():
    """validate_config raises a clear ValueError when a required key is missing."""
    with pytest.raises(ValueError, match="reporting_threshold"):
        validate_config({"rolling_window_hours": 72, "min_transaction_count": 3})
