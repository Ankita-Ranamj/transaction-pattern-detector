# Design Note: Deterministic Detection vs. LLM Explanation

## Where the Boundary Is Drawn

The service is split into two strictly separated stages:

- **Stage A (`detector.py`)** is 100% deterministic. Pure functions ingest validated `Transaction` objects and a `DetectionConfig`, filter to eligible credits (`amount < reporting_threshold`), evaluate a sliding `rolling_window_hours` window using exact `datetime` and `Decimal` arithmetic, and emit `StructuringEvidence` objects containing the exact transaction IDs, amounts, total, and window boundaries.
- **Stage B (`explainer.py`)** is strictly a narrator. `build_messages()` serializes only `StructuringEvidence.to_dict()` into the prompt for Groq (`openai/gpt-oss-20b`). The LLM never sees raw CSV rows, counterparties, channels, or unflagged accounts, and its system prompt explicitly forbids recalculating totals, windows, or flag decisions.

## Why This Boundary Improves Reliability, Consistency, and Explainability

1. **Reliability & Consistency:** Compliance rules require identical inputs to produce identical flags every time. Pure Python comparisons (`<`, `>`, `<=`) with `Decimal` and `datetime` are 100% reproducible and fast to unit-test.
2. **Explainability & Auditability:** Every flag in `main.py` is backed by exact, verifiable transaction IDs and sums computed before any LLM call runs. If a regulator or analyst asks why `ACC-1001` was flagged, the answer points directly to `find_structuring_patterns()` in `detector.py`.
3. **Graceful Degradation & Cost Control:** Because Stage B only runs for already-flagged accounts (6 calls on 510 rows) and is optional behind `--explain`, missing keys, timeouts, or `HTTP 429` rate limits never break core detection.

## Alternative Considered and Rejected

**Rejected alternative:** Passing each account's raw transaction list to the LLM and asking it to both detect structuring (checking the 72-hour window and \$50,000 threshold) and write the explanation, or using the LLM as a second-stage filter on borderline cases.

**Why rejected:** LLMs are non-deterministic and prone to subtle arithmetic and timestamp-window errors—especially on deliberate near-misses like `ACC-2001` (amounts equal to `50000.0`) or `ACC-2002` (72 hours + 1 minute). It would also increase token usage and rate-limit exposure by sending hundreds of unflagged transactions, and would make it impossible to guarantee that identical inputs always yield identical compliance flags.
