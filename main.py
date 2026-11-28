"""
main.py — Command-line interface for the Polarisk Transaction Pattern Detector.

Loads configuration from JSON and transactions from CSV, runs the
deterministic structuring detector in detector.py, and displays the
results in either a readable terminal format or structured JSON.
"""

import argparse
import json
import sys
from typing import List, Optional

from detector import (
    DetectionConfig,
    StructuringEvidence,
    detect_structuring,
    load_transactions,
    validate_config,
)
from explainer import ExplanationResult, explain_all


def load_config(config_path: str) -> DetectionConfig:
    """Load and validate detection settings from a JSON file."""
    try:
        with open(config_path, encoding="utf-8") as f:
            raw_config = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in configuration file '{config_path}': {exc.msg} "
            f"(line {exc.lineno}, column {exc.colno})"
        )

    if not isinstance(raw_config, dict):
        raise ValueError(
            f"Configuration file '{config_path}' must contain a JSON object."
        )

    return validate_config(raw_config)


def build_json_report(
    evidence_list: List[StructuringEvidence],
    config: DetectionConfig,
    total_transactions: int,
    validation_errors: List[str],
    explanations: Optional[List[ExplanationResult]] = None,
) -> dict:
    """Build a JSON-serializable summary of detection results."""
    flagged_accounts = sorted({ev.account_id for ev in evidence_list})
    patterns_out = []
    for idx, ev in enumerate(evidence_list):
        item = ev.to_dict()
        if explanations is not None and idx < len(explanations):
            item["explanation"] = explanations[idx].explanation
            item["explanation_error"] = explanations[idx].error
        patterns_out.append(item)

    return {
        "config": {
            "reporting_threshold": str(config.reporting_threshold),
            "rolling_window_hours": config.rolling_window_hours,
            "min_transaction_count": config.min_transaction_count,
        },
        "summary": {
            "valid_transactions": total_transactions,
            "row_validation_errors": len(validation_errors),
            "flagged_account_count": len(flagged_accounts),
            "flagged_pattern_count": len(evidence_list),
        },
        "validation_errors": validation_errors,
        "flagged_patterns": patterns_out,
    }


def format_text_report(
    evidence_list: List[StructuringEvidence],
    config: DetectionConfig,
    total_transactions: int,
    validation_errors: List[str],
    explanations: Optional[List[ExplanationResult]] = None,
) -> str:
    """Format detection results as a clear, readable terminal report."""
    flagged_accounts = sorted({ev.account_id for ev in evidence_list})
    lines = [
        "=== Polarisk Transaction Pattern Detector ===",
        (
            f"Config: threshold={config.reporting_threshold}, "
            f"window={config.rolling_window_hours}h, "
            f"min_count={config.min_transaction_count}"
        ),
        f"Transactions loaded: {total_transactions} valid",
    ]

    if validation_errors:
        lines.append(
            f"Row validation warnings ({len(validation_errors)} skipped):"
        )
        for err in validation_errors:
            lines.append(f"  - {err}")

    lines.append(f"Flagged accounts: {len(flagged_accounts)}")

    if not evidence_list:
        lines.append("")
        lines.append("No structuring patterns detected.")
        return "\n".join(lines)

    for idx, ev in enumerate(evidence_list):
        lines.append("")
        lines.append(f"Account: {ev.account_id} [{ev.flag_type}]")
        lines.append(
            f"  Combined amount : {ev.combined_amount} "
            f"(threshold: {ev.reporting_threshold})"
        )
        lines.append(
            f"  Window          : {ev.window_start.isoformat()} to "
            f"{ev.window_end.isoformat()} "
            f"({ev.actual_window_duration_hours}h of {ev.window_hours}h max)"
        )
        lines.append(f"  Transactions ({ev.transaction_count}):")
        for txn_id, amount in zip(ev.transaction_ids, ev.transaction_amounts):
            lines.append(f"    - {txn_id}: {amount}")

        if explanations is not None and idx < len(explanations):
            exp = explanations[idx]
            if exp.explanation:
                lines.append(f"  Analyst explanation: {exp.explanation}")
            else:
                lines.append(f"  Explanation unavailable: {exp.error}")

    return "\n".join(lines)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Detect structuring patterns in transaction CSV data."
    )
    parser.add_argument(
        "--csv",
        default="transactions.csv",
        help="Path to the input transactions CSV file (default: transactions.csv)",
    )
    parser.add_argument(
        "--config",
        default="config.json",
        help="Path to the JSON configuration file (default: config.json)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print detection results as structured JSON",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Generate optional LLM analyst explanations for flagged accounts",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Run the CLI and return an exit code (0 on success, 1 on error)."""
    args = parse_args(argv)

    try:
        config = load_config(args.config)
        transactions, validation_errors = load_transactions(args.csv)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    evidence_list = detect_structuring(transactions, config)
    explanations = explain_all(evidence_list) if args.explain else None

    if args.json:
        report = build_json_report(
            evidence_list, config, len(transactions), validation_errors, explanations
        )
        print(json.dumps(report, indent=2))
    else:
        print(
            format_text_report(
                evidence_list, config, len(transactions), validation_errors, explanations
            )
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
