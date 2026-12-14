"""Deterministic A/B comparison analyzer and test feasibility calculator."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any

from data.db_client import CaseEvidence


def analyze_completed_ab_tests(
    request: dict[str, Any],
    evidence: CaseEvidence,
) -> list[dict[str, Any]]:
    """Reconstruct completed A/B comparisons visible by `as_of`."""
    if not evidence.ab_tests:
        return []

    as_of = evidence.as_of
    objective = request["objective"]
    sec_name = request["secondary_metric"]
    sec_op = request["secondary_operator"]
    sec_limit = float(request["secondary_limit_pct"])

    del_map = {d["delivery_id"]: d for d in evidence.deliveries}
    out_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in evidence.outcome_reports:
        if r["stage"] == "outcome":
            out_by_del[r["delivery_id"]].append(r)

    sec_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in evidence.secondary_reports:
        if r["metric"] == sec_name:
            sec_by_del[r["delivery_id"]].append(r)

    by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evidence.ab_tests:
        by_comp[row["comparison_id"]].append(row)

    results: list[dict[str, Any]] = []
    for comp_id, rows in sorted(by_comp.items()):
        changed = sorted({r["changed_element"] for r in rows if r.get("changed_element")})
        held_fixed = sorted({r["held_fixed"] for r in rows if r.get("held_fixed")})
        assignment_methods = sorted({r["assignment_method"] for r in rows if r.get("assignment_method")})

        arms_map: dict[str, list[str]] = defaultdict(list)
        for r in rows:
            arms_map[r["arm_id"]].append(r["delivery_id"])

        arm_summaries: list[dict[str, Any]] = []
        for arm_id in sorted(arms_map.keys()):
            d_ids = arms_map[arm_id]
            dels = [del_map[did] for did in d_ids if did in del_map]
            ad_ids = sorted({d["ad_id"] for d in dels})
            spend = round(sum(float(d["spend_usd"]) for d in dels), 2)

            out_recs = [r for did in d_ids for r in out_by_del[did]]
            out_pending = any(
                r["count"] is None or (r.get("settles_on") and r["settles_on"] > as_of)
                for r in out_recs
            )
            outcomes = None if (not out_recs or out_pending) else sum(int(r["count"]) for r in out_recs)

            sec_recs = [r for did in d_ids for r in sec_by_del[did]]
            sec_pending = any(
                r["numerator"] is None
                or r["denominator"] is None
                or (r.get("settles_on") and r["settles_on"] > as_of)
                for r in sec_recs
            )
            if not sec_recs or sec_pending:
                sec_num, sec_den, sec_pct, meets = None, None, None, None
            else:
                sec_num = sum(int(r["numerator"]) for r in sec_recs)
                sec_den = sum(int(r["denominator"]) for r in sec_recs)
                sec_pct = round((sec_num / sec_den) * 100.0, 2) if sec_den > 0 else None
                if sec_pct is None:
                    meets = None
                elif sec_op == "<=":
                    meets = sec_pct <= sec_limit
                else:
                    meets = sec_pct >= sec_limit

            cpo = round(spend / outcomes, 2) if (outcomes and outcomes > 0) else None
            arm_summaries.append(
                {
                    "arm_id": arm_id,
                    "ad_ids": ad_ids,
                    "delivery_ids": d_ids,
                    "spend_usd": spend,
                    "qualifying_outcomes": outcomes,
                    "cost_per_outcome": cpo,
                    "secondary_num": sec_num,
                    "secondary_den": sec_den,
                    "secondary_pct": sec_pct,
                    "meets_limit": meets,
                }
            )

        results.append(
            {
                "comparison_id": comp_id,
                "arms": sorted(arms_map.keys()),
                "changed_elements": changed,
                "held_fixed": held_fixed,
                "assignment_methods": assignment_methods,
                "isolates_single_element": len(changed) == 1,
                "arm_summaries": arm_summaries,
            }
        )

    return results


def compute_test_feasibility(
    arm_cost_usd: float | None,
    num_arms: int,
    one_time_fee_usd: float,
    available_for_test_usd: float,
    as_of: str,
    delivery_days: int | None = None,
    reporting_days: int | None = None,
    result_needed_by: str | None = None,
) -> dict[str, Any]:
    """Compute exact test budget and deadline feasibility fields."""
    out: dict[str, Any] = {}
    if arm_cost_usd is not None:
        est = round(arm_cost_usd * num_arms + one_time_fee_usd, 2)
        out["estimated_cost_usd"] = int(est) if abs(est - round(est)) < 1e-6 else est
        out["available_for_test_usd"] = (
            int(available_for_test_usd)
            if abs(available_for_test_usd - round(available_for_test_usd)) < 1e-6
            else round(available_for_test_usd, 2)
        )
        out["fits_budget"] = est <= available_for_test_usd + 1e-6

    if result_needed_by and delivery_days is not None and reporting_days is not None:
        as_of_dt = datetime.strptime(as_of, "%Y-%m-%d").date()
        need_dt = datetime.strptime(result_needed_by, "%Y-%m-%d").date()
        settle_dt = as_of_dt + timedelta(days=delivery_days + reporting_days)
        out["fits_deadline"] = settle_dt <= need_dt

    return out
