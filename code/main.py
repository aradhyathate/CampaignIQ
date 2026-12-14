"""CLI entry point to run the Orchestrate marketing campaign agent."""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Ensure code/ is on sys.path regardless of working directory
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.orchestrator import CampaignAgent
from agent.trace_logger import TraceLogger
from config import DATASET_DIR, EVALUATION_DIR, MAX_WORKERS, REPO_ROOT


OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def run_pipeline(
    input_csv: Path,
    output_csv: Path,
    offline: bool = False,
    limit: int | None = None,
    workers: int = MAX_WORKERS,
) -> dict:
    with open(input_csv, encoding="utf-8", newline="") as f:
        requests = list(csv.DictReader(f))

    if limit is not None:
        requests = requests[:limit]

    trace_logger = TraceLogger()
    agent = CampaignAgent(trace_logger=trace_logger, offline=offline)

    results_by_id: dict[str, dict] = {}
    if workers <= 1 or len(requests) <= 1:
        for req in requests:
            row = agent.process_request(req)
            results_by_id[req["case_id"]] = row
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(agent.process_request, req): req["case_id"] for req in requests}
            for fut in as_completed(futures):
                cid = futures[fut]
                results_by_id[cid] = fut.result()

    # Preserve input row order, UTF-8 with LF line endings
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for req in requests:
            writer.writerow(results_by_id[req["case_id"]])

    usage_summary = trace_logger.summarize_usage(total_requests=len(requests))
    usage_json_path = EVALUATION_DIR / "usage_summary.json"
    usage_json_path.parent.mkdir(parents=True, exist_ok=True)
    import json
    usage_json_path.write_text(json.dumps(usage_summary, indent=2), encoding="utf-8")
    return usage_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Orchestrate Marketing Campaign Agent.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DATASET_DIR / "marketing_requests.csv",
        help="Input requests CSV path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "output.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministic engine + fallback without calling Gemini API.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N requests.")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="Parallel worker threads.")
    args = parser.parse_args()

    summary = run_pipeline(
        input_csv=args.input,
        output_csv=args.output,
        offline=args.offline,
        limit=args.limit,
        workers=args.workers,
    )
    print(f"Generated {args.output} ({summary['total_requests']} requests).")
    print(
        f"Model calls: {summary['total_calls']}, "
        f"Total tokens: {summary['total_tokens']}, "
        f"Est. cost: ${summary['estimated_total_cost_usd']:.6f}"
    )


if __name__ == "__main__":
    main()
