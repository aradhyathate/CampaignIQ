"""CLI entry point to evaluate output.csv and generate evaluation.md & usage_report.md."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DATASET_DIR, EVALUATION_DIR, REPO_ROOT, TRACES_DIR
from evaluation.checks import CaseVerdict, evaluate_case


def write_evaluation_md(verdicts: list[CaseVerdict], out_path: Path) -> None:
    passed = sum(1 for v in verdicts if v.verdict == "PASS")
    warned = sum(1 for v in verdicts if v.verdict == "WARN")
    failed = sum(1 for v in verdicts if v.verdict == "FAIL")

    lines = [
        "# Evaluation Report",
        "",
        "## Summary",
        "",
        f"- **Total Scored Requests Evaluated:** {len(verdicts)}",
        f"- **PASS:** {passed}",
        f"- **WARN:** {warned}",
        f"- **FAIL:** {failed}",
        "",
        "## Per-Case Verdicts",
        "",
        "| `case_id` | Verdict | Evidence | Reasoning | Decision | Notes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for v in verdicts:
        ev = "PASS" if v.evidence_ok else "FAIL"
        re_s = "PASS" if v.reasoning_ok else "FAIL"
        de = "PASS" if v.decision_ok else "FAIL"
        notes = v.details.replace("|", "/")
        lines.append(f"| `{v.case_id}` | **{v.verdict}** | {ev} | {re_s} | {de} | {notes} |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_usage_report_md(usage_json_path: Path, out_path: Path) -> None:
    if usage_json_path.exists():
        u = json.loads(usage_json_path.read_text(encoding="utf-8"))
    else:
        u = {
            "total_requests": 0,
            "total_calls": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_tokens": 0,
            "avg_tokens_per_request": 0,
            "estimated_total_cost_usd": 0.0,
            "estimated_cost_per_request_usd": 0.0,
            "by_model": [],
        }

    lines = [
        "# Token Usage and Cost Report",
        "",
        "## Run Totals",
        "",
        f"- **Provider:** Google Gemini (`google-genai`)",
        f"- **Total Requests:** {u['total_requests']}",
        f"- **Total Model Calls:** {u['total_calls']}",
        f"- **Total Input Tokens:** {u['total_input_tokens']:,}",
        f"- **Total Output Tokens:** {u['total_output_tokens']:,}",
        f"- **Total Tokens:** {u['total_tokens']:,}",
        f"- **Average Tokens per Request:** {u['avg_tokens_per_request']:,.2f}",
        f"- **Estimated Total Cost (USD):** ${u['estimated_total_cost_usd']:.6f}",
        f"- **Estimated Cost per Request (USD):** ${u['estimated_cost_per_request_usd']:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if u["by_model"]:
        for m in u["by_model"]:
            lines.append(
                f"| `{m['model']}` | {m['calls']} | {m['input_tokens']:,} | "
                f"{m['output_tokens']:,} | {m['total_tokens']:,} | ${m['estimated_cost_usd']:.6f} |"
            )
    else:
        lines.append("| *(offline deterministic run — no LLM calls)* | 0 | 0 | 0 | 0 | $0.000000 |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate output.csv and generate reports.")
    parser.add_argument("--input", type=Path, default=DATASET_DIR / "marketing_requests.csv")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "output.csv")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8", newline="") as f:
        requests = list(csv.DictReader(f))
    with open(args.output, encoding="utf-8", newline="") as f:
        out_rows = {r["case_id"]: r for r in csv.DictReader(f)}

    verdicts: list[CaseVerdict] = []
    for req in requests:
        cid = req["case_id"]
        row = out_rows.get(cid)
        if not row:
            verdicts.append(CaseVerdict(cid, "FAIL", False, False, False, "Missing row in output.csv"))
            continue
        trace_path = TRACES_DIR / f"{cid}.json"
        trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else None
        verdicts.append(evaluate_case(req, row, trace))

    eval_md = EVALUATION_DIR / "evaluation.md"
    usage_md = EVALUATION_DIR / "usage_report.md"
    write_evaluation_md(verdicts, eval_md)
    write_usage_report_md(EVALUATION_DIR / "usage_summary.json", usage_md)

    passed = sum(1 for v in verdicts if v.verdict == "PASS")
    print(f"Evaluated {len(verdicts)} cases: {passed} PASS, {len(verdicts) - passed} WARN/FAIL.")
    print(f"Wrote {eval_md} and {usage_md}.")


if __name__ == "__main__":
    main()
