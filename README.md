# CampaignIQ

**Hybrid deterministic + Google Gemini multimodal campaign allocation and creative intelligence agent** built for **HackerRank Orchestrate — December 2026 ("Are the Campaigns Working?")**.

Designed for zero-hallucination marketing budget decisions across **30 client campaigns** and **500 scored requests**: strict `as_of` temporal cutoff filtering across 8 SQLite databases, exact `stage='outcome'` vs. `funnel` separation, global multi-cap budget optimization (`budget_usd`, `scope.max_spend_usd`, `ad_limits.max_spend_usd`), A/B comparison arm pooling and isolation checks, conditional OpenCV `.jpg`/`.mp4` keyframe extraction for Gemini multimodal inspection, Pydantic schema enforcement, deterministic post-generation verification, and an automated 3-pillar evaluator (**Evidence**, **Reasoning**, **Decision**).

> **Stack:** Python 3.13 · Google Gemini (`google-genai`, `gemini-3.5-flash-lite`) · Pydantic v2 · SQLite3 (read-only URI) · OpenCV (`cv2`) · Pillow (`PIL`) · `python-dotenv` · `pytest`

---

## Table of Contents

- [System Architecture](#system-architecture)
- [Engineering Highlights](#engineering-highlights)
- [Capability & Requirement Matrix](#capability--requirement-matrix)
- [Data & Output Contracts](#data--output-contracts)
- [Repository Structure](#repository-structure)
- [Local Development Setup](#local-development-setup)
- [Environment Variables](#environment-variables)
- [Verification & Benchmark Results](#verification--benchmark-results)
- [Evaluator Walkthrough Notes](#evaluator-walkthrough-notes)
- [Documentation Index](#documentation-index)

---

## System Architecture

```mermaid
flowchart LR
  subgraph Data["Data & Temporal Cutoff Layer (code/data/)"]
    DB["8 SQLite Databases\n(read-only URI, as_of cutoff)"]
    BR["30 Campaign Briefs\n(LRU-cached Markdown)"]
    MV["OpenCV Media Inspector\n(.jpg & .mp4 segment keyframes)"]
  end

  subgraph Engine["Deterministic Engine (code/engine/)"]
    MT["metrics.py\n(Primary, Secondary & Status)"]
    OP["optimizer.py\n(Global Multi-Cap Allocator)"]
    AB["ab_analyzer.py\n(A/B Pooling & Test Feasibility)"]
  end

  subgraph Agent["Gemini Multimodal Agent (code/agent/)"]
    OR["orchestrator.py\n(Conditional Visuals + Backoff)"]
    VR["verifier.py\n(Budget, Citation & JSON Repair)"]
    TL["trace_logger.py\n(Per-Case Traces & Token Cost)"]
  end

  subgraph Eval["3-Pillar Evaluator (code/evaluation/)"]
    EV["checks.py & main.py\n(Evidence · Reasoning · Decision)"]
    RP["evaluation.md & usage_report.md"]
  end

  AI["Gemini API\n(gemini-3.5-flash-lite)\n+ Offline Fallback"]

  DB --> MT
  BR --> OR
  MT --> OP
  DB --> AB
  MT --> OR
  OP --> OR
  AB --> OR
  MV -- "Conditional frames" --> OR
  OR <--> AI
  OR --> VR
  VR --> TL
  VR --> EV
  TL --> EV
  EV --> RP
```

---

## Engineering Highlights

- **Zero-Hallucination Deterministic Grounding:** All SQLite queries, metric ratios, secondary-limit checks, and budget allocations are computed deterministically in `code/engine/` *before* the LLM runs. Gemini never invents spend numbers, outcome counts, or cap arithmetic.
- **Strict `as_of` Temporal & Stage Hygiene:** `db_client.py` enforces `delivery_date <= as_of`, `reported_on <= as_of`, and `effective_on <= as_of`. `metrics.py` separates `stage == 'outcome'` from `stage == 'funnel'` and classifies pending reports (`settles_on > as_of` or `numerator IS NULL`) as `status: "pending"` with `value: null, meets_limit: null`.
- **Global Multi-Cap Budget Optimizer:** `optimizer.py` ranks all qualifying `(ad_id, scope_id)` pairs across `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` objectives while enforcing `eligible == 1`, `meets_limit == True`, `budget_usd`, `scope.max_spend_usd`, and `ad_limits.max_spend_usd` (allowing a second-best ad in the same scope when an ad-level cap binds).
- **Conditional Multimodal Creative Inspection:** `media_inspector.py` extracts `.jpg` stills and `.mp4` keyframes (opening frame + `video_segment_metrics` midpoints, capped at 768px JPEG) via OpenCV *only* when creative details, video segments, or A/B tests are relevant—saving tokens on purely tabular requests.
- **Post-Generation Verifier & Auto-Repair:** `verifier.py` enforces `sum(allocations) + unallocated_budget_usd == budget_usd`, strips any invalid or post-cutoff `source_id`s, validates `ab_tests` `comparison_id`s, and serializes compact single-line JSON arrays.

---

## Capability & Requirement Matrix

| ID | Capability / Requirement | Status |
|---|---|---|
| **R1** | Read-only SQLite evidence retrieval with strict `as_of` cutoff (`db_client.py`) | Complete |
| **R2** | All 3 objectives (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`) + `<=` / `>=` secondary limits | Complete |
| **R3** | Multi-level cap optimization (`budget_usd`, `scope.max_spend_usd`, `ad_limits.max_spend_usd`) | Complete |
| **R4** | Completed A/B test arm pooling, isolation checks, and proposed test feasibility (`ab_analyzer.py`) | Complete |
| **R5** | Conditional `.jpg` & `.mp4` keyframe extraction via OpenCV (`media_inspector.py`) | Complete |
| **R6** | Structured Gemini synthesis (`google-genai` + Pydantic `AgentSynthesisOutput`) with retries & `--offline` fallback | Complete |
| **R7** | Deterministic budget, citation, and compact JSON verifier (`verifier.py`) | Complete |
| **R8** | 3-pillar full-run evaluator (`evaluation.md`) & token/cost telemetry (`usage_report.md`) | Complete |

---

## Data & Output Contracts

### Input Sources (`dataset/`)

| Source | Contents |
|---|---|
| `marketing_requests.csv` | 500 scored requests (`case_id`, `campaign_id`, `question`, `as_of`, `budget_usd`, `objective`, `secondary_*`) |
| `sample_marketing_requests.csv` / `sample_output.csv` | 37 worked reference requests and ground-truth plans |
| `campaign_briefs/*.md` | Goals, target audiences, qualifying outcomes, budgets, and deadlines for 30 campaigns |
| `case_scopes.sqlite` | 1,239 market/audience/placement scopes with `eligible` (`1`, `0`, `NULL`) and `max_spend_usd` |
| `ads.sqlite` & `media/` | 221 client (`207`) and peer (`14`) creatives, copy, CTAs, and `.jpg`/`.mp4` assets |
| `delivery_report.sqlite` | 2,155 delivery rows (`impressions`, `clicks`, `interactions`, `video_starts`, `spend_usd`) |
| `outcome_reports.sqlite` | 4,571 rows split across `stage='funnel'` (`2,289`) and `stage='outcome'` (`2,282`) |
| `secondary_reports.sqlite` | 2,193 secondary metric rows with `numerator`, `denominator`, `window_days`, `settles_on` |
| `ad_limits.sqlite` | 792 ad-specific spend/capacity limits with `effective_on` and `reported_on` |
| `ab_tests.sqlite` | 210 A/B test delivery assignments (`comparison_id`, `arm_id`, `changed_element`, `held_fixed`) |
| `video_segment_metrics.sqlite` | 594 video playback & CTA engagement rows by `segment_start_ms`–`segment_end_ms` |

### Output Schema (`output.csv`)

8 columns in exact order (UTF-8, LF line endings, compact single-line JSON arrays):

`case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale`

---

## Repository Structure

```text
hackerrank-orchestrate-december26/
├── code/
│   ├── main.py                     # CLI entry point -> ../output.csv
│   ├── config.py                   # Paths, env vars, model routing & pricing table
│   ├── requirements.txt            # Python dependencies
│   ├── .env.example                # Environment variable template
│   ├── README.md                   # Solution-specific documentation
│   ├── data/
│   │   ├── db_client.py            # Read-only SQLite client with as_of cutoff
│   │   ├── brief_loader.py         # Campaign brief markdown loader
│   │   └── media_inspector.py      # Image & video keyframe extractor (OpenCV)
│   ├── engine/
│   │   ├── metrics.py              # Primary/secondary metric & status calculator
│   │   ├── optimizer.py            # Global multi-constraint budget allocator
│   │   └── ab_analyzer.py          # A/B comparison & test feasibility engine
│   ├── agent/
│   │   ├── orchestrator.py         # Gemini multimodal agent & fallback
│   │   ├── prompts.py              # Pydantic AgentSynthesisOutput schema & system prompt
│   │   ├── verifier.py             # Budget, citation & JSON contract verifier
│   │   └── trace_logger.py         # Per-case trace writer & token/cost aggregator
│   ├── evaluation/
│   │   ├── main.py                 # Evaluator CLI -> evaluation.md & usage_report.md
│   │   ├── checks.py               # Evidence, Reasoning, Decision checks
│   │   ├── evaluation.md           # 500-case verdict report
│   │   └── usage_report.md         # Token & cost report
│   └── tests/
│       └── test_samples.py         # Automated pytest suite against 37 worked samples
├── dataset/                        # Challenge SQLite DBs, CSVs, briefs, and media
├── problem_statement.md            # Complete challenge contract
├── SUBMISSION.md                   # Packaging and upload instructions
├── AGENTS.md                       # Transcript & workspace rules
└── agent_trace_instructions.md     # Coding-agent trace export guide
```

---

## Local Development Setup

```bash
# 1. Install dependencies (Python 3.10+)
pip install -r code/requirements.txt

# 2. Configure environment variables
cp code/.env.example code/.env
# Edit code/.env and set GEMINI_API_KEY

# 3. Run the agent on all 500 scored requests -> output.csv
python code/main.py --workers 8

# Optional: run deterministic offline mode without Gemini API calls
python code/main.py --offline

# 4. Run the 3-pillar evaluator -> code/evaluation/evaluation.md & usage_report.md
python code/evaluation/main.py

# 5. Run the pytest regression suite
python -m pytest code/tests/test_samples.py -v
```

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GEMINI_API_KEY` | Yes (live mode) | `""` | Google Gemini API key loaded from `code/.env` |
| `GEMINI_MODEL_FAST` | No | `gemini-3.5-flash-lite` | Primary model for structured synthesis |
| `GEMINI_MODEL_REASONING` | No | `gemini-3.5-flash` | Reasoning/multimodal model (falls back to `GEMINI_MODEL_FAST` on error) |
| `MAX_WORKERS` | No | `4` | Parallel worker threads in `code/main.py` |
| `REQUEST_TIMEOUT_SEC` | No | `60` | Per-request Gemini API timeout in seconds |

---

## Verification & Benchmark Results

All checks below were executed on the codebase in this repository:

| Check | Scope | Result |
|---|---|---|
| `pytest` (`code/tests/test_samples.py`) | 37 worked samples, media extractor, verifier, offline pipeline | **4 passed in 1.79s** (**37/37** exact `allocations_json` & `unallocated_budget_usd` match) |
| Offline Baseline (`code/main.py --offline`) | All 500 scored requests | **500 PASS, 0 WARN, 0 FAIL** |
| Live Gemini Run (`code/main.py --workers 8`) | All 500 scored requests (`gemini-3.5-flash-lite`) | **473 PASS, 27 WARN** (auto-repaired citations), **0 FAIL** (**500/500** Evidence, Reasoning & Decision checks passed) |
| Token & Cost Telemetry (`usage_report.md`) | Full 500-case live Gemini run | **1,262 calls**, **884,551 total tokens** (`1,769.10` avg/request), **\$0.109431 total** (**\$0.000219/request**) |

---

## Evaluator Walkthrough Notes

1. **Zero-Hallucination Math:** Verify in `code/engine/metrics.py` and `code/engine/optimizer.py` that all primary/secondary metrics and USD allocations are computed deterministically before Gemini is called.
2. **Temporal & Stage Isolation:** Verify in `code/data/db_client.py` that all SQL queries filter by `<= as_of`, and in `code/engine/metrics.py` that only `stage == 'outcome'` counts toward qualifying outcomes.
3. **Output Contract Integrity:** `output.csv` contains 501 lines (1 header + 500 data rows) in UTF-8 with LF line endings and compact single-line JSON arrays.

---

## Documentation Index

- [`problem_statement.md`](./problem_statement.md) — Official HackerRank Orchestrate December 2026 challenge contract
- [`SUBMISSION.md`](./SUBMISSION.md) — Deliverable packaging and upload checklist
- [`dataset/output_json.md`](./dataset/output_json.md) — JSON field specification for `output.csv`
- [`code/README.md`](./code/README.md) — Solution-level setup and reproduction guide
- [`code/evaluation/evaluation.md`](./code/evaluation/evaluation.md) — Per-case verdicts across all 500 scored requests
- [`code/evaluation/usage_report.md`](./code/evaluation/usage_report.md) — Token usage and cost breakdown
