"""Deterministic post-generation verifier for contract, math, and citation integrity."""

from __future__ import annotations

import json
from typing import Any

from data.db_client import CaseEvidence


def collect_valid_source_ids(evidence: CaseEvidence) -> set[str]:
    """Return all source IDs that exist in the `as_of`-filtered evidence."""
    ids: set[str] = {evidence.case_id, evidence.campaign_id}
    for s in evidence.scopes:
        ids.add(s["scope_id"])
    for d in evidence.deliveries:
        ids.add(d["delivery_id"])
    for ad_id in evidence.ads:
        ids.add(ad_id)
    for r in evidence.outcome_reports:
        ids.add(r["report_id"])
    for r in evidence.secondary_reports:
        ids.add(r["report_id"])
    for l in evidence.ad_limits:
        ids.add(l["limit_id"])
    for t in evidence.ab_tests:
        ids.add(t["comparison_id"])
    for v in evidence.video_segments:
        ids.add(v["segment_report_id"])
    return ids


def verify_and_repair_row(
    request: dict[str, Any],
    evidence: CaseEvidence,
    allocations: list[dict[str, Any]],
    unallocated_budget: int | float,
    decision_metrics: list[dict[str, Any]],
    creative_recs: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    evidence_refs: list[dict[str, Any]],
    rationale: str,
) -> tuple[dict[str, Any], list[str]]:
    """Verify contract compliance and repair minor citation/formatting issues.

    Returns:
        (csv_row_dict, warnings_list)
    """
    warnings: list[str] = []
    budget = float(request["budget_usd"])

    # 1. Budget reconciliation
    alloc_sum = round(sum(float(a["allocation_usd"]) for a in allocations), 2)
    if abs((alloc_sum + float(unallocated_budget)) - budget) > 1e-2:
        warnings.append(f"Budget mismatch: alloc={alloc_sum}, unalloc={unallocated_budget}, budget={budget}")
        unallocated_budget = round(max(0.0, budget - alloc_sum), 2)
        if abs(unallocated_budget - round(unallocated_budget)) < 1e-6:
            unallocated_budget = int(round(unallocated_budget))

    # 2. Citation validation against as_of-filtered evidence
    valid_ids = collect_valid_source_ids(evidence)
    clean_refs: list[dict[str, Any]] = []
    seen_refs: set[str] = set()
    for ref in evidence_refs:
        sid = ref.get("source_id")
        if sid in valid_ids and sid not in seen_refs:
            clean_refs.append({"source_id": sid, "detail": ref.get("detail", "")})
            seen_refs.add(sid)
        elif sid not in valid_ids:
            warnings.append(f"Removed invalid/future source_id: {sid}")

    # Ensure core case_id and funded scope/ad/limit refs are always cited
    if evidence.case_id not in seen_refs:
        clean_refs.insert(
            0,
            {
                "source_id": evidence.case_id,
                "detail": f"Objective {request['objective']}, budget ${request['budget_usd']}, cutoff {request['as_of']}.",
            },
        )
        seen_refs.add(evidence.case_id)

    for a in allocations:
        sid = a["scope"]["scope_id"]
        if sid not in seen_refs and sid in valid_ids:
            clean_refs.append({"source_id": sid, "detail": f"Funded eligible scope {sid}."})
            seen_refs.add(sid)

    # 3. Clean creative_recommendations & comparisons
    valid_ab_ids = {t["comparison_id"] for t in evidence.ab_tests}
    clean_crec = []
    for item in creative_recs:
        cleaned = {k: v for k, v in item.items() if v is not None or k in {"ad_variant_id", "element", "proposed_change"}}
        if cleaned.get("source_id") and cleaned["source_id"] not in valid_ids:
            cleaned.pop("source_id", None)
        clean_crec.append(cleaned)

    clean_comp = []
    for item in comparisons:
        if item.get("status") == "analyzed":
            cid = item.get("comparison_id")
            if cid not in valid_ab_ids:
                if len(valid_ab_ids) == 1:
                    item = {**item, "comparison_id": next(iter(valid_ab_ids))}
                else:
                    # Not a recorded A/B test in ab_tests.sqlite; omit invalid analyzed entry
                    continue
        elif item.get("status") == "proposed" and not item.get("decision_rule"):
            item = {**item, "decision_rule": "Switch if primary metric improves and secondary metric stays within limit."}
        clean_comp.append({k: v for k, v in item.items() if v is not None or k == "comparison_id"})

    # 4. Compact single-line JSON serialization
    row = {
        "case_id": request["case_id"],
        "allocations_json": json.dumps(allocations, ensure_ascii=False, separators=(",", ":")),
        "unallocated_budget_usd": str(unallocated_budget),
        "decision_metrics_json": json.dumps(decision_metrics, ensure_ascii=False, separators=(",", ":")),
        "creative_recommendations_json": json.dumps(clean_crec, ensure_ascii=False, separators=(",", ":")),
        "comparisons_json": json.dumps(clean_comp, ensure_ascii=False, separators=(",", ":")),
        "evidence_refs_json": json.dumps(clean_refs, ensure_ascii=False, separators=(",", ":")),
        "rationale": " ".join((rationale or "").split()),
    }
    return row, warnings
