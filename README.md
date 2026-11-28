# Polarisk Transaction Pattern Detector

A small Python service that detects **transaction structuring** in financial transaction data using a two-stage architecture:

1. **Stage A — Deterministic Detector (`detector.py`)**: Pure, deterministic Python functions that identify structuring patterns and return exact evidence.
2. **Stage B — LLM-Assisted Explainer (`explainer.py`)**: Optional Groq LLM integration (`openai/gpt-oss-20b`) that turns Stage A's precomputed evidence into a one-paragraph analyst summary.

**Core rule:** The LLM never sees raw CSV rows, never performs calculations, and never decides whether an account is flagged.

---

## Problem Being Solved

**Structuring** occurs when multiple deposits—each individually below a regulatory reporting threshold—are made into the same monitored account within a rolling time window, and their combined amount exceeds the threshold.

For each account, the detector checks that all of the following hold:
1. Transaction `direction` is `credit`.
2. Every transaction in the pattern has `amount < reporting_threshold` (strictly below).
3. At least `min_transaction_count` qualifying transactions occur in the same `account_id`.
4. All transactions in the pattern fall within `rolling_window_hours` (inclusive `<=` boundary on exact `datetime` timestamps, not calendar days).
5. The combined `Decimal` sum is `> reporting_threshold` (strictly above).

---

## How the Detector Works

1. `load_transactions()` validates the CSV header and each row (required columns, positive `Decimal` amount, `credit`/`debit` direction, ISO `datetime` timestamp).
2. `find_eligible_credits()` keeps only `credit` transactions strictly below `reporting_threshold`, groups them by `account_id`, and sorts each account's list chronologically.
3. `find_structuring_patterns()` sweeps a sliding window anchored at each transaction (`timestamp <= anchor + rolling_window_hours`), checks `min_transaction_count` and `combined_amount > reporting_threshold`, and removes strict subset windows so overlapping anchors do not produce duplicate alerts.
4. `detect_structuring()` returns a list of `StructuringEvidence` objects sorted by `account_id` and `window_start`.

---

## Project Structure

```text
polarisk-transaction-detector/
├── main.py              # CLI entry point (--csv, --config, --json, --explain)
├── detector.py          # Stage A: pure deterministic structuring detector
├── explainer.py         # Stage B: optional Groq LLM narrative generator
├── config.json          # Configurable detection parameters
├── transactions.csv     # Supplied synthetic dataset (510 transactions)
├── requirements.txt     # Python dependencies (pytest, python-dotenv, requests)
├── .env.example         # Placeholder for GROQ_API_KEY
├── .gitignore           # Excludes .env, .venv/, __pycache__/, .pytest_cache/
├── README.md            # Setup and usage instructions
├── DESIGN.md            # Short design note on the Stage A / Stage B boundary
├── DECISIONS.md         # Engineering decision log
└── tests/
    ├── __init__.py
    ├── test_detector.py # Deterministic detector unit tests (10 tests)
    ├── test_cli.py      # CLI and error-handling tests (7 tests)
    └── test_explainer.py# Mocked LLM explainer tests (10 tests)
```

---

## Setup & Installation

- **Python version:** Tested with Python `3.11.9` (standard library + 3 lightweight packages).

### 1. Create and activate a virtual environment

On Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

On macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Detector

### Deterministic detection only (no API key required)

```bash
python main.py
```

### Structured JSON output

```bash
python main.py --json
```

### Custom CSV or configuration file

```bash
python main.py --csv path/to/transactions.csv --config path/to/config.json
```

### Enabling the optional LLM Explainer (`--explain`)

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Add your free Groq API key from [console.groq.com](https://console.groq.com) to `.env`:
   ```env
   GROQ_API_KEY=your_actual_key_here
   ```
3. Run with `--explain` (uses `openai/gpt-oss-20b` by default):
   ```bash
   python main.py --explain
   ```
   Or combine with JSON output:
   ```bash
   python main.py --json --explain
   ```

If `GROQ_API_KEY` is missing, invalid, or rate-limited (`HTTP 429`), the CLI still prints all deterministic Stage A flags and notes that the explanation is unavailable.

---

## Running Unit Tests

Run the full test suite (all 27 tests run offline using mocked API responses for Stage B):

```bash
python -m pytest -v
```

---

## Expected Output Format

Running `python main.py` on the supplied dataset prints:

```text
=== Polarisk Transaction Pattern Detector ===
Config: threshold=50000, window=72h, min_count=3
Transactions loaded: 510 valid
Flagged accounts: 6

Account: ACC-1001 [STRUCTURING]
  Combined amount : 52500 (threshold: 50000)
  Window          : 2026-01-06T08:00:00 to 2026-01-06T17:00:00 (9.0h of 72h max)
  Transactions (4):
    - T1000: 14800
    - T1001: 13200
    - T1002: 12900
    - T1003: 11600
...
```

---

## Key Design Decisions & Limitations

- **Inclusive window boundary (`<=`):** A transaction occurring at exactly `rolling_window_hours` after the anchor transaction is included.
- **Exact `Decimal` arithmetic:** Monetary amounts and threshold comparisons use `Decimal` to avoid floating-point rounding issues.
- **Maximal-window deduplication:** Overlapping candidate windows that are strict subsets of a larger qualifying window are removed so each pattern is reported once.
- **Scope:** Implements structuring detection only (no UI, database, or additional typologies).
