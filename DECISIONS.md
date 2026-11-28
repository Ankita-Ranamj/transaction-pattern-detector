# DECISIONS.md

---

## 1. The core boundary / constraint decision

I enforced a strict two-stage boundary: Stage A (`detector.py`) performs all filtering, sliding-window evaluation, `Decimal` summation, and flagging deterministically, while Stage B (`explainer.py`) receives only `StructuringEvidence.to_dict()` to generate a one-paragraph analyst summary. In addition, I chose an inclusive rolling-window boundary (`<= rolling_window_hours`) and maximal-set subset deduplication so overlapping anchor windows do not produce duplicate alerts for the same cluster. I chose the exact 72-hour boundary as a key edge case because the detector must apply the configured rolling window consistently: a transaction occurring exactly 72 hours after the starting transaction is included under the inclusive boundary rule, while one occurring even slightly later is excluded, preventing off-by-one and comparison errors.

## 2. What you considered and rejected

I considered sending per-account raw transactions to the LLM to either detect structuring directly or re-score borderline cases, and rejected it because LLMs are non-deterministic and unreliable on exact boundary arithmetic (such as `50000.0 == threshold` or `72h + 1 minute`). I also rejected calendar-day grouping in favor of a true timestamp-based sliding window, and rejected reporting every overlapping anchor window separately because it creates noisy duplicate evidence.

## 3. Where you used an AI coding agent, and what you did with its output

- **Core boundary decision (Section 1):** The strict deterministic/LLM split was required by the assignment specification; the AI coding agent proposed the specific `StructuringEvidence.to_dict()` schema, inclusive `<=` 72-hour boundary, and maximal-set subset deduplication, which I reviewed against the dataset's near-misses (`ACC-2001`, `ACC-2002`) and accepted.
- **Stage A detector (`detector.py`) & unit tests (`tests/test_detector.py`):** I asked the agent to implement pure-function detection with `Decimal` and `datetime` plus 8+ edge-case tests. I kept the core sliding-window logic and all 10 unit tests after verifying all 6 expected accounts were flagged and all 9 near-misses were excluded.
- **CLI (`main.py`) & tests (`tests/test_cli.py`):** I asked the agent for a minimal `argparse` CLI with `--csv`, `--config`, and `--json`. I accepted it as-is after verifying text and JSON outputs and error exit codes.
- **Stage B explainer (`explainer.py`) & tests (`tests/test_explainer.py`):** I asked the agent for an optional `--explain` integration using Groq (`openai/gpt-oss-20b`) with mocked tests. When I tested it live with `python main.py --explain`, the agent's initial `max_tokens=250` setting caused `openai/gpt-oss-20b` reasoning tokens to exhaust the budget before producing `content` (5 empty responses, 1 truncated). Together with the agent, I debugged the live response structure (`message.reasoning` + `finish_reason="length"`), raised `DEFAULT_MAX_TOKENS` to `1024`, added safe diagnostic logging (without secrets), and added a mocked test for `finish_reason="length"`.
- **Call volume decision:** Only flagged patterns trigger an LLM call (6 calls on the 510-row dataset, well below Groq's 30 req/min free tier). `explain_all()` checks for a valid key upfront and stops remaining calls if `HTTP 429` is returned rather than retrying endlessly.

## 4. What you're least sure about

Maximal-window subset deduplication in `find_structuring_patterns()`: if a single account had two genuinely distinct structuring bursts that partially overlapped by one or two transactions, keeping only non-subset maximal windows works cleanly for separate clusters, but could collapse an overlapping sub-pattern in an unusual multi-burst sequence. The supplied dataset has at most one structuring cluster per account, so multi-burst overlap was not exercised by real data.

## 5. Time spent and where it went

Built iteratively across guided phases (Phase 0 data inspection through Phase 6 documentation) with an AI coding agent, including live debugging of the Groq `openai/gpt-oss-20b` `max_tokens` / reasoning-token issue.
### Time Spent

Estimated total development time: **7 hours**

| Activity | Time spent |
|---|---:|
| Understanding requirements and planning architecture | 1 hour |
| Implementing deterministic transaction detector | 2 hours |
| Writing and running unit tests | 1.5 hours |
| CLI implementation and integration | 1 hour |
| Groq LLM explainer integration and debugging | 1 hour |
| Documentation and final verification | 0.5 hour |
| **Total** | **7 hours** |

These are estimated development-time allocations.

## 6. Anything you'd do differently with more time

With more time, I would add a deterministic severity/confidence score (e.g., based on how far above `reporting_threshold` the combined sum is and how compressed the window is) and add a unit test specifically for two partially overlapping structuring bursts on the same account.
