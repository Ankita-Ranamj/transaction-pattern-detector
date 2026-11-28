"""
detector.py — Deterministic structuring detection engine.

This module contains pure functions that detect possible transaction
structuring patterns. It uses no LLM or external API calls.
Given the same inputs, it always produces the same outputs.

Structuring: Multiple credit transactions, each individually below a
reporting threshold, deposited into the same account within a rolling
time window, where their combined amount exceeds the threshold.
"""

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Transaction:
    """A single validated transaction."""

    txn_id: str
    account_id: str
    counterparty: str
    amount: Decimal
    direction: str          # "credit" or "debit"
    timestamp: datetime
    channel: str


@dataclass
class StructuringEvidence:
    """Evidence for one detected structuring pattern.

    Every field is computed deterministically so that the same inputs
    always produce the same evidence.
    """

    account_id: str
    flag_type: str                        # Always "STRUCTURING"
    transaction_ids: List[str]
    transaction_amounts: List[Decimal]
    transaction_count: int
    combined_amount: Decimal
    reporting_threshold: Decimal
    window_hours: int
    window_start: datetime                # Earliest txn timestamp in pattern
    window_end: datetime                  # Latest txn timestamp in pattern
    actual_window_duration_hours: float   # Actual span between first and last

    def to_dict(self) -> dict:
        """Convert to a JSON-serialisable dictionary."""
        return {
            "account_id": self.account_id,
            "flag_type": self.flag_type,
            "transaction_ids": self.transaction_ids,
            "transaction_amounts": [str(a) for a in self.transaction_amounts],
            "transaction_count": self.transaction_count,
            "combined_amount": str(self.combined_amount),
            "reporting_threshold": str(self.reporting_threshold),
            "window_hours": self.window_hours,
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
            "actual_window_duration_hours": self.actual_window_duration_hours,
        }


@dataclass
class DetectionConfig:
    """Validated detection configuration."""

    reporting_threshold: Decimal
    rolling_window_hours: int
    min_transaction_count: int


# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------

def validate_config(raw_config: dict) -> DetectionConfig:
    """Validate the configuration dictionary and return a DetectionConfig.

    Raises ValueError with a clear message if any value is missing or
    invalid.  The caller is responsible for loading and parsing the JSON.
    """

    required_keys = [
        "reporting_threshold",
        "rolling_window_hours",
        "min_transaction_count",
    ]

    for key in required_keys:
        if key not in raw_config:
            raise ValueError(f"Missing required config key: '{key}'")

    # --- reporting_threshold --------------------------------------------------
    try:
        threshold = Decimal(str(raw_config["reporting_threshold"]))
    except (InvalidOperation, TypeError):
        raise ValueError(
            f"Invalid reporting_threshold: '{raw_config['reporting_threshold']}'. "
            "Must be a valid number."
        )
    if threshold <= 0:
        raise ValueError(
            f"reporting_threshold must be positive, got {threshold}"
        )

    # --- rolling_window_hours -------------------------------------------------
    window = raw_config["rolling_window_hours"]
    if not isinstance(window, (int, float)) or window <= 0:
        raise ValueError(
            f"rolling_window_hours must be a positive number, got '{window}'"
        )
    window = int(window)

    # --- min_transaction_count ------------------------------------------------
    min_count = raw_config["min_transaction_count"]
    if not isinstance(min_count, int) or min_count < 1:
        raise ValueError(
            f"min_transaction_count must be a positive integer, got '{min_count}'"
        )

    return DetectionConfig(
        reporting_threshold=threshold,
        rolling_window_hours=window,
        min_transaction_count=min_count,
    )


# ---------------------------------------------------------------------------
# Transaction validation
# ---------------------------------------------------------------------------

VALID_DIRECTIONS = {"credit", "debit"}

REQUIRED_COLUMNS = {
    "txn_id", "account_id", "counterparty",
    "amount", "direction", "timestamp", "channel",
}


def validate_transaction(
    row: dict, row_number: int
) -> Tuple[Optional[Transaction], Optional[str]]:
    """Validate one CSV row and return a Transaction or an error string.

    Parameters
    ----------
    row : dict
        A single row from csv.DictReader.
    row_number : int
        1-based row number (header = 1) for error messages.
    """

    # --- Check all required columns are present and non-empty -----------------
    for col in REQUIRED_COLUMNS:
        if col not in row:
            return None, f"Row {row_number}: missing column '{col}'"
        if not row[col] or row[col].strip() == "":
            return None, f"Row {row_number}: empty value for '{col}'"

    # --- Amount ---------------------------------------------------------------
    try:
        amount = Decimal(row["amount"].strip())
    except (InvalidOperation, AttributeError):
        return None, f"Row {row_number}: invalid amount '{row['amount']}'"
    if amount <= 0:
        return None, f"Row {row_number}: amount must be positive, got {amount}"

    # --- Direction ------------------------------------------------------------
    direction = row["direction"].strip().lower()
    if direction not in VALID_DIRECTIONS:
        return None, (
            f"Row {row_number}: invalid direction '{row['direction']}', "
            "expected 'credit' or 'debit'"
        )

    # --- Timestamp ------------------------------------------------------------
    try:
        timestamp = datetime.fromisoformat(row["timestamp"].strip())
    except (ValueError, AttributeError):
        return None, f"Row {row_number}: invalid timestamp '{row['timestamp']}'"

    return Transaction(
        txn_id=row["txn_id"].strip(),
        account_id=row["account_id"].strip(),
        counterparty=row["counterparty"].strip(),
        amount=amount,
        direction=direction,
        timestamp=timestamp,
        channel=row["channel"].strip(),
    ), None


def load_transactions(
    csv_path: str,
) -> Tuple[List[Transaction], List[str]]:
    """Load and validate transactions from a CSV file.

    Returns
    -------
    transactions : list[Transaction]
        All rows that passed validation.
    errors : list[str]
        Human-readable messages for every row that failed validation.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist.
    ValueError
        If the header is missing required columns or the file is empty.
    """

    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            # --- Check header -------------------------------------------------
            if reader.fieldnames is None:
                raise ValueError("CSV file is empty or has no header row")

            header_cols = {col.strip() for col in reader.fieldnames}
            missing_cols = REQUIRED_COLUMNS - header_cols
            if missing_cols:
                raise ValueError(
                    f"CSV is missing required columns: {sorted(missing_cols)}"
                )

            transactions: List[Transaction] = []
            errors: List[str] = []

            for row_number, row in enumerate(reader, start=2):
                txn, error = validate_transaction(row, row_number)
                if txn is not None:
                    transactions.append(txn)
                else:
                    errors.append(error)

            if not transactions and not errors:
                raise ValueError(
                    "CSV file contains a header but no data rows"
                )

            return transactions, errors

    except FileNotFoundError:
        raise FileNotFoundError(f"Transaction file not found: {csv_path}")


# ---------------------------------------------------------------------------
# Structuring detection — core algorithm
# ---------------------------------------------------------------------------

def find_eligible_credits(
    transactions: List[Transaction],
    threshold: Decimal,
) -> Dict[str, List[Transaction]]:
    """Group transactions by account, keeping only eligible credits.

    A credit is eligible for structuring analysis when:
    - direction is 'credit'
    - amount is *strictly less than* the reporting threshold

    Returns a dict mapping account_id → time-sorted list of eligible
    transactions.
    """

    accounts: Dict[str, List[Transaction]] = defaultdict(list)

    for txn in transactions:
        if txn.direction == "credit" and txn.amount < threshold:
            accounts[txn.account_id].append(txn)

    # Sort each account's transactions by timestamp so the sliding
    # window can sweep left-to-right.
    for account_id in accounts:
        accounts[account_id].sort(key=lambda t: t.timestamp)

    return dict(accounts)


def find_structuring_patterns(
    eligible_txns: List[Transaction],
    config: DetectionConfig,
) -> List[StructuringEvidence]:
    """Find structuring patterns in one account's eligible credits.

    Algorithm — sliding window
    --------------------------
    1.  For each transaction *i* (the "anchor"), collect every transaction
        whose timestamp is at most *rolling_window_hours* after the anchor.

        BOUNDARY RULE: a transaction exactly at anchor + window IS INCLUDED
        (<=, not <).  This is the safer compliance interpretation and is
        documented in DECISIONS.md.

    2.  If that set has >= min_transaction_count transactions AND the sum
        is strictly > reporting_threshold, record it as a candidate.

    3.  Deduplicate: if one candidate's transaction set is a subset of
        another's, discard the subset.  This avoids confusing duplicate
        evidence for the same underlying activity without silently
        discarding truly separate patterns.

    Returns a list of StructuringEvidence, sorted by window_start.
    """

    if len(eligible_txns) < config.min_transaction_count:
        return []

    window_delta = timedelta(hours=config.rolling_window_hours)
    threshold = config.reporting_threshold
    min_count = config.min_transaction_count

    # --- Step 1: collect all qualifying candidate windows ---------------------
    candidates: List[Tuple[frozenset, List[Transaction]]] = []

    for i in range(len(eligible_txns)):
        anchor_time = eligible_txns[i].timestamp
        window_end_limit = anchor_time + window_delta

        # Gather every eligible txn within the window (inclusive boundary)
        window_txns: List[Transaction] = []
        for j in range(i, len(eligible_txns)):
            if eligible_txns[j].timestamp <= window_end_limit:
                window_txns.append(eligible_txns[j])
            else:
                # Sorted by time, so nothing after j will fit either
                break

        # Check the two remaining conditions
        if len(window_txns) < min_count:
            continue

        combined = sum(
            (t.amount for t in window_txns), Decimal("0")
        )
        if combined <= threshold:
            continue

        txn_id_set = frozenset(t.txn_id for t in window_txns)
        candidates.append((txn_id_set, window_txns))

    # --- Step 2: deduplicate — remove strict subsets --------------------------
    # Sort largest-first so we keep the maximal sets.
    candidates.sort(key=lambda c: len(c[0]), reverse=True)

    kept_sets: List[frozenset] = []
    unique_patterns: List[List[Transaction]] = []

    for txn_id_set, window_txns in candidates:
        is_subset = any(txn_id_set <= kept for kept in kept_sets)
        if not is_subset:
            kept_sets.append(txn_id_set)
            unique_patterns.append(window_txns)

    # --- Step 3: build evidence objects, sorted by window start ---------------
    unique_patterns.sort(key=lambda txns: txns[0].timestamp)

    results: List[StructuringEvidence] = []
    for window_txns in unique_patterns:
        combined = sum(
            (t.amount for t in window_txns), Decimal("0")
        )
        span = window_txns[-1].timestamp - window_txns[0].timestamp
        span_hours = round(span.total_seconds() / 3600, 2)

        evidence = StructuringEvidence(
            account_id=window_txns[0].account_id,
            flag_type="STRUCTURING",
            transaction_ids=[t.txn_id for t in window_txns],
            transaction_amounts=[t.amount for t in window_txns],
            transaction_count=len(window_txns),
            combined_amount=combined,
            reporting_threshold=threshold,
            window_hours=config.rolling_window_hours,
            window_start=window_txns[0].timestamp,
            window_end=window_txns[-1].timestamp,
            actual_window_duration_hours=span_hours,
        )
        results.append(evidence)

    return results


def detect_structuring(
    transactions: List[Transaction],
    config: DetectionConfig,
) -> List[StructuringEvidence]:
    """Detect structuring patterns across all accounts.

    This is the main entry point.  It is a pure function: same inputs
    always produce the same outputs, with no network calls, no
    randomness, and no LLM involvement.

    Steps
    -----
    1. Filter to eligible credits (direction='credit', amount < threshold).
    2. Group by account_id.
    3. Apply sliding-window detection per account.
    4. Return all evidence sorted by account_id then window_start.
    """

    eligible_by_account = find_eligible_credits(
        transactions, config.reporting_threshold
    )

    all_evidence: List[StructuringEvidence] = []

    for account_id in sorted(eligible_by_account.keys()):
        patterns = find_structuring_patterns(
            eligible_by_account[account_id], config
        )
        all_evidence.extend(patterns)

    return all_evidence
