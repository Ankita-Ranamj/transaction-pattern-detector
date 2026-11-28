"""
Unit tests for the CLI and CSV/JSON integration in main.py.
"""

import json

from main import main


def test_cli_runs_on_supplied_data_text_output(capsys):
    """Running main() with default supplied files prints all 6 flagged accounts."""
    exit_code = main([])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Transactions loaded: 510 valid" in captured.out
    assert "Flagged accounts: 6" in captured.out
    for acc in ["ACC-1001", "ACC-1002", "ACC-1003", "ACC-1004", "ACC-1005", "ACC-1006"]:
        assert acc in captured.out
    assert "ACC-2001" not in captured.out
    assert "ACC-2002" not in captured.out


def test_cli_json_output_is_valid_and_complete(capsys):
    """Running main(['--json']) outputs valid JSON with expected summary and evidence."""
    exit_code = main(["--json"])

    assert exit_code == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)

    assert data["summary"]["valid_transactions"] == 510
    assert data["summary"]["flagged_account_count"] == 6
    assert data["summary"]["flagged_pattern_count"] == 6
    assert [p["account_id"] for p in data["flagged_patterns"]] == [
        "ACC-1001",
        "ACC-1002",
        "ACC-1003",
        "ACC-1004",
        "ACC-1005",
        "ACC-1006",
    ]


def test_cli_missing_csv_returns_error(tmp_path, capsys):
    """Missing CSV file prints a clear error to stderr and exits with code 1."""
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "reporting_threshold": 50000,
                "rolling_window_hours": 72,
                "min_transaction_count": 3,
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(["--csv", str(tmp_path / "missing.csv"), "--config", str(config_file)])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Transaction file not found" in captured.err


def test_cli_missing_config_returns_error(tmp_path, capsys):
    """Missing config file prints a clear error to stderr and exits with code 1."""
    exit_code = main(["--config", str(tmp_path / "missing.json")])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Configuration file not found" in captured.err


def test_cli_invalid_json_config_returns_error(tmp_path, capsys):
    """Malformed JSON in config file prints a clear error and exits with code 1."""
    bad_config = tmp_path / "bad.json"
    bad_config.write_text("{not valid json", encoding="utf-8")

    exit_code = main(["--config", str(bad_config)])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Invalid JSON" in captured.err


def test_cli_malformed_csv_missing_column_returns_error(tmp_path, capsys):
    """CSV missing required columns prints a clear error and exits with code 1."""
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "reporting_threshold": 50000,
                "rolling_window_hours": 72,
                "min_transaction_count": 3,
            }
        ),
        encoding="utf-8",
    )
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("txn_id,account_id\nT1,ACC-1\n", encoding="utf-8")

    exit_code = main(["--csv", str(bad_csv), "--config", str(config_file)])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "missing required columns" in captured.err


def test_cli_reports_row_validation_warnings_and_continues(tmp_path, capsys):
    """Malformed rows are reported as warnings while valid rows are still processed."""
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "reporting_threshold": 50000,
                "rolling_window_hours": 72,
                "min_transaction_count": 3,
            }
        ),
        encoding="utf-8",
    )
    csv_file = tmp_path / "mixed.csv"
    csv_file.write_text(
        "txn_id,account_id,counterparty,amount,direction,timestamp,channel\n"
        "T1,ACC-1,CP-1,not_a_number,credit,2026-01-01T08:00:00,NEFT\n"
        "T2,ACC-1,CP-2,10000,credit,2026-01-01T09:00:00,NEFT\n",
        encoding="utf-8",
    )

    exit_code = main(["--csv", str(csv_file), "--config", str(config_file)])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Transactions loaded: 1 valid" in captured.out
    assert "Row validation warnings (1 skipped):" in captured.out
    assert "invalid amount" in captured.out
