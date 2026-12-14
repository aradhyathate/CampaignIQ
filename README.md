# Orchestrate Campaign Allocation & Creative Intelligence Agent

## 1. Overview
A hybrid **deterministic + Google Gemini multimodal AI agent** built for the **HackerRank Orchestrate — December 2026 ("Are the Campaigns Working?")** challenge. Given 500 campaign budget-review requests across 30 clients, the system retrieves `as_of`-filtered evidence from 8 SQLite databases and 30 campaign briefs, computes exact primary and secondary metrics, solves multi-constraint budget allocations, inspects ad images and video segments with Gemini when creative details matter, verifies every output against the submission contract, and audits all 500 decisions with a 3-pillar evaluator.

## 2. Problem Statement & Motivation
Marketing agency budget reviews require balancing competing objectives (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`), strict secondary metric limits (e.g., return rate `<= 8%`, uninstall rate `<= 10%`), multi-level spend caps (`budget_usd`, `scope.max_spend_usd`, `ad_limits.max_spend_usd`), temporal reporting cutoffs (`as_of`, `reported_on`, `settles_on`), and subtle traps such as `funnel` vs `outcome` stages or ineligible scopes. Pure LLM solutions hallucinate arithmetic or leak post-cutoff data; pure rule scripts miss unstructured creative, video-timestamp, and A/B test-design nuances.

## 3. Proposed Solution & Differentiation
- **Zero-Hallucination Deterministic Grounding:** All SQLite queries, `as_of` cutoff filtering, `stage == 'outcome'` filtering, secondary-limit checks, and multi-cap budget optimization are executed deterministically in Python before the LLM reasons.
- **Conditional Multimodal Inspection:** `media_inspector.py` extracts `.jpg` images and `.mp4` keyframes (opening + `video_segment_metrics` timestamp windows) via OpenCV only when the request or video metrics involve creative analysis, minimizing token cost.
- **Structured Schema Enforcement & Self-Verification:** Gemini outputs are constrained via Pydantic `response_schema` (`AgentSynthesisOutput`), then audited by `verifier.py` for budget reconciliation (`sum(allocations) + unallocated == budget_usd`), `as_of` citation validity, and compact single-line JSON formatting.
- **Model Tiering:** Routes standard requests to `gemini-2.5-flash` and multimodal/A/B-heavy requests to `gemini-2.5-pro` (configurable via `.env`).

## 4. Key Features & Capabilities
- Strict `as_of` temporal filtering (`delivery_date <= as_of`, `reported_on <= as_of`, `effective_on <= as_of`, and `settles_on > as_of` -> `pending`).
- Global multi-cap allocation optimizer supporting `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` (including per-ad signed contributions and multi-ad funding within a scope when `ad_limits` bind).
- Completed A/B test reconstruction (arm pooling, isolation check, primary/secondary evaluation) and proposed test budget/deadline feasibility math.
- Per-case JSON trace logging (`code/evaluation/traces/<case_id>.json`) and automated token/cost accounting (`code/evaluation/usage_report.md`).
- Full-run 3-pillar evaluator (`code/evaluation/evaluation.md`) grading **Evidence**, **Reasoning**, and **Decision** for all 500 scored cases.

## 5. System Architecture & Workflow
1. **Data Layer (`data/`):** `db_client.py` loads `as_of`-filtered records from all 8 SQLite databases; `brief_loader.py` caches the 30 markdown briefs; `media_inspector.py` extracts image/video frames.
2. **Deterministic Engine (`engine/`):** `metrics.py` computes `decision_metrics_json`; `optimizer.py` computes optimal `allocations_json` and `unallocated_budget_usd`; `ab_analyzer.py` pools `ab_tests` and evaluates test feasibility.
3. **Agent Layer (`agent/`):** `orchestrator.py` combines deterministic context + conditional visuals, calls Gemini (`google-genai`) with exponential backoff retries, falls back deterministically if offline, and validates via `verifier.py`.
4. **Evaluation Layer (`evaluation/`):** `checks.py` and `main.py` audit `output.csv` and traces to generate `evaluation.md` and `usage_report.md`.

## 6. Technologies & Tools Used
- **Language:** Python 3.13
- **LLM SDK:** `google-genai` (Google Gemini `gemini-2.5-flash` / `gemini-2.5-pro`)
- **Validation & Schemas:** `pydantic`
- **Multimodal Processing:** `opencv-python` (`cv2`), `pillow` (`PIL`)
- **Storage:** `sqlite3` (read-only URI mode), CSV, JSON
- **Testing:** `pytest`

## 7. Gemini Integration & Configuration
- Uses the official `google-genai` SDK (`genai.Client(api_key=GEMINI_API_KEY)`).
- Reads `GEMINI_API_KEY` from environment variables or `code/.env` via `python-dotenv`.
- Uses `response_mime_type="application/json"` and `response_schema=AgentSynthesisOutput` with `temperature=0.1` and 3-attempt exponential backoff.
- **Nondeterminism & Cost Note:** Deterministic metrics and allocations are 100% reproducible; Gemini synthesis (`rationale`, `creative_recommendations_json`, `comparisons_json` prose) has minor run-to-run phrasing variance even at `temperature=0.1`. Exact token counts and estimated costs for the run are recorded in `evaluation/usage_report.md`.

## 8. Project Structure
```text
code/
├── main.py                     # CLI entry point -> ../output.csv
├── config.py                   # Paths, env vars, model routing & pricing
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── README.md                   # Solution documentation
├── data/
│   ├── db_client.py            # Read-only SQLite client with as_of cutoff
│   ├── brief_loader.py         # Campaign brief markdown loader
│   └── media_inspector.py      # Image & video keyframe extractor
├── engine/
│   ├── metrics.py              # Primary/secondary metric & status engine
│   ├── optimizer.py            # Multi-constraint budget allocator
│   └── ab_analyzer.py          # A/B comparison & test feasibility engine
├── agent/
│   ├── orchestrator.py         # Gemini multimodal agent & fallback
│   ├── prompts.py              # Pydantic output schema & system prompt
│   ├── verifier.py             # Budget, citation & JSON contract verifier
│   └── trace_logger.py         # Trace writer & token/cost aggregator
├── evaluation/
│   ├── main.py                 # Evaluator CLI -> evaluation.md & usage_report.md
│   ├── checks.py               # Evidence, Reasoning, Decision checks
│   ├── evaluation.md           # 500-case verdict report
│   └── usage_report.md         # Token & cost report
└── tests/
    └── test_samples.py         # Regression suite against 37 worked samples
```

## 9. Prerequisites & Dependencies
- Python 3.10+
- Install dependencies from the repository root:
```bash
pip install -r code/requirements.txt
```

## 10. Environment Variable Configuration
Copy `code/.env.example` to `code/.env` and set your Gemini API key:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL_FAST=gemini-2.5-flash
GEMINI_MODEL_REASONING=gemini-2.5-pro
MAX_WORKERS=4
REQUEST_TIMEOUT_SEC=60
```
Never commit `.env` or include API keys in submission archives.

## 11. How to Run the Agent & Evaluator
From the repository root:
```bash
# 1. Generate output.csv for all 500 scored requests (uses Gemini when GEMINI_API_KEY is set)
python code/main.py

# Optional: run deterministic offline mode without API calls
python code/main.py --offline

# 2. Run the 3-pillar evaluator and generate evaluation/evaluation.md + evaluation/usage_report.md
python code/evaluation/main.py
```

## 12. Testing Instructions
Run the `pytest` suite (verifies 37/37 exact allocation & unallocated budget matches against `dataset/sample_output.csv`, media extraction, verifier repairs, and end-to-end evaluation):
```bash
python -m pytest code/tests/test_samples.py -v
```

## 13. How Comparisons & Evaluation Work
- **A/B Comparisons:** `ab_analyzer.py` groups `ab_tests` deliveries visible by `as_of` per `comparison_id` and `arm_id`, pools `stage='outcome'` and secondary counts, checks whether `changed_element` isolates a single variable, and feeds the exact arm metrics to Gemini.
- **Evaluator:** `evaluation/checks.py` independently re-queries the SQLite databases at `as_of` and grades every row in `output.csv` on **Evidence** (valid `as_of` `source_id`s), **Reasoning** (exact secondary-limit checks, valid `comparison_id`s, non-empty rationale), and **Decision** (eligibility, secondary limit, `scope.max_spend_usd`, `ad_limits.max_spend_usd`, and budget reconciliation).

## 14. Known Limitations & Future Improvements
- Without `GEMINI_API_KEY` configured, `--offline` mode populates deterministic metrics, allocations, and A/B summaries, but leaves `creative_recommendations_json` empty (`[]`) and uses template rationales.
- Future improvements include adding an automated second-pass Gemini judge for qualitative `rationale` scoring and caching extracted video frames across cases sharing the same `ad_id`.
