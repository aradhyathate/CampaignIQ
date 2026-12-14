"""Three-pillar deterministic evaluator checks: Evidence, Reasoning, Decision."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from agent.verifier import collect_valid_source_ids
from data.db_client import CaseEvidence, load_case_evidence
from engine.metrics import compute_decision_metrics
from engine.optimizer import _compute_ad_cap


@dataclass
class CaseVerdict:
    case_id: str
    verdict: str  # PASS | WARN | FAIL
    evidence_ok: bool
    reasoning_ok: bool
    decision_ok: bool
    details: str


def evaluate_case(
    request: dict[str, Any],
    output_row: dict[str, str],
    trace: dict[str, Any] | None = None,
) -> CaseVerdict:
    case_id = request["case_id"]
    evidence: CaseEvidence = load_case_evidence(case_id, request["campaign_id"], request["as_of"])
    valid_ids = collect_valid_source_ids(evidence)

    issues: list[str] = []
    warnings: list[str] = []

    # Parse JSON columns safely
    try:
        allocs = json.loads(output_row["allocations_json"])
        unalloc = float(output_row["unallocated_budget_usd"])
        d_metrics = json.loads(output_row["decision_metrics_json"])
        crecs = json.loads(output_row["creative_recommendations_json"])
        comps = json.loads(output_row["comparisons_json"])
        refs = json.loads(output_row["evidence_refs_json"])
    except Exception as exc:
        return CaseVerdict(case_id, "FAIL", False, False, False, f"Invalid JSON/number format: {exc}")

    # 1. EVIDENCE CHECK
    evidence_ok = True
    if not refs:
        evidence_ok = False
        issues.append("evidence_refs_json is empty")
    for ref in refs:
        sid = ref.get("source_id")
        if sid not in valid_ids:
            evidence_ok = False
            issues.append(f"Invalid or post-cutoff source_id: {sid}")

    # 2. REASONING CHECK
    reasoning_ok = True
    _, enriched = compute_decision_metrics(request, evidence)
    dm_map = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in d_metrics}
    for key, exp in enriched.items():
        got = dm_map.get(key)
        if not got:
            reasoning_ok = False
            issues.append(f"Missing decision_metrics entry for {key}")
            continue
        if got["secondary"]["meets_limit"] != exp["secondary"]["meets_limit"]:
            reasoning_ok = False
            issues.append(f"Secondary limit check mismatch for {key}")

    for comp in comps:
        if comp.get("status") == "analyzed":
            cid = comp.get("comparison_id")
            if cid not in valid_ids:
                reasoning_ok = False
                issues.append(f"Analyzed comparison_id not in as_of evidence: {cid}")
        elif comp.get("status") == "proposed":
            if not comp.get("decision_rule"):
                warnings.append("Proposed comparison missing decision_rule")

    for rec in crecs:
        sid = rec.get("source_id")
        if sid and sid not in valid_ids:
            reasoning_ok = False
            issues.append(f"Creative recommendation cites invalid source_id: {sid}")

    if not (output_row.get("rationale") or "").strip():
        reasoning_ok = False
        issues.append("Empty rationale")

    # 3. DECISION CHECK
    decision_ok = True
    budget = float(request["budget_usd"])
    alloc_sum = round(sum(float(a["allocation_usd"]) for a in allocs), 2)
    if abs((alloc_sum + unalloc) - budget) > 1e-2:
        decision_ok = False
        issues.append(f"Budget mismatch: {alloc_sum} + {unalloc} != {budget}")

    scope_map = {s["scope_id"]: s for s in evidence.scopes}
    scope_spend_used: dict[str, float] = {}
    for a in allocs:
        ad_id = a["ad_variant_id"]
        sid = a["scope"]["scope_id"]
        amt = float(a["allocation_usd"])
        scope = scope_map.get(sid)
        if not scope or scope["eligible"] != 1:
            decision_ok = False
            issues.append(f"Funded ineligible scope {sid}")
            continue
        info = enriched.get((ad_id, sid))
        if not info or info["secondary"]["meets_limit"] is not True:
            decision_ok = False
            issues.append(f"Funded {(ad_id, sid)} does not pass secondary limit")
        ad_cap = _compute_ad_cap(ad_id, sid, evidence.ad_limits)
        if ad_cap is not None and amt > ad_cap + 1e-6:
            decision_ok = False
            issues.append(f"Allocation ${amt} exceeds ad_limit ${ad_cap} for {(ad_id, sid)}")
        scope_spend_used[sid] = scope_spend_used.get(sid, 0.0) + amt

    for sid, used in scope_spend_used.items():
        smax = scope_map[sid].get("max_spend_usd")
        if smax is not None and used > float(smax) + 1e-6:
            decision_ok = False
            issues.append(f"Scope spend ${used} exceeds scope cap ${smax} for {sid}")

    if trace and trace.get("warnings"):
        warnings.extend(trace["warnings"])

    if not (evidence_ok and reasoning_ok and decision_ok):
        verdict = "FAIL"
        detail = "; ".join(issues)
    elif warnings:
        verdict = "WARN"
        detail = "; ".join(warnings)
    else:
        verdict = "PASS"
        detail = "All evidence, reasoning, and decision checks passed."

    return CaseVerdict(case_id, verdict, evidence_ok, reasoning_ok, decision_ok, detail)
