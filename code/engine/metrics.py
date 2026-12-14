"""Deterministic primary and secondary metric calculator respecting `as_of`."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from data.db_client import CaseEvidence


def _check_secondary_limit(value: float | None, operator: str, limit: float) -> bool | None:
    if value is None:
        return None
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    if operator == "<":
        return value < limit
    if operator == ">":
        return value > limit
    return None


def compute_decision_metrics(
    request: dict[str, Any],
    evidence: CaseEvidence,
    per_ad_contribution_usd: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    """Compute decision_metrics_json rows and internal enriched stats per (ad_id, scope_id).

    Returns:
        (decision_metrics_list, enriched_map)
        where enriched_map[(ad_id, scope_id)] includes spend_usd, outcomes, primary/secondary,
        source_ids, and scope eligibility.
    """
    as_of = evidence.as_of
    objective = request["objective"]
    sec_name = request["secondary_metric"]
    sec_op = request["secondary_operator"]
    sec_limit = float(request["secondary_limit_pct"])

    outcome_val = float(request["outcome_value_usd"]) if request.get("outcome_value_usd") else None
    incentive_cost = float(request["incentive_cost_usd"]) if request.get("incentive_cost_usd") else 0.0

    scope_map = {s["scope_id"]: s for s in evidence.scopes}

    # Index reports by delivery_id
    outcomes_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in evidence.outcome_reports:
        outcomes_by_del[r["delivery_id"]].append(r)

    sec_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in evidence.secondary_reports:
        sec_by_del[r["delivery_id"]].append(r)

    # Group deliveries by (ad_id, scope_id) for eligible or client scopes
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in evidence.deliveries:
        scope = scope_map.get(d["scope_id"])
        if not scope:
            continue
        # Only include client scopes (eligible is 0 or 1; NULL is peer)
        if scope["eligible"] is None:
            continue
        grouped[(d["ad_id"], d["scope_id"])].append(d)

    metrics_rows: list[dict[str, Any]] = []
    enriched: dict[tuple[str, str], dict[str, Any]] = {}

    for (ad_id, scope_id), dels in sorted(grouped.items()):
        scope = scope_map[scope_id]
        spend_usd = round(sum(float(d["spend_usd"]) for d in dels), 2)
        delivery_ids = [d["delivery_id"] for d in dels]

        # Primary outcomes: strictly stage == 'outcome'
        outcome_recs: list[dict[str, Any]] = []
        for d in dels:
            for r in outcomes_by_del[d["delivery_id"]]:
                if r["stage"] == "outcome":
                    outcome_recs.append(r)

        outcome_source_ids = [r["report_id"] for r in outcome_recs]
        has_pending_outcome = any(
            r["count"] is None or (r.get("settles_on") and r["settles_on"] > as_of)
            for r in outcome_recs
        )

        if not outcome_recs:
            qual_outcomes = None
            primary_status = "unavailable"
        elif has_pending_outcome:
            qual_outcomes = None
            primary_status = "pending"
        else:
            qual_outcomes = sum(int(r["count"]) for r in outcome_recs)
            primary_status = "confirmed"

        # Compute primary metric value & unit
        if primary_status != "confirmed" or qual_outcomes is None:
            primary_val = None
        elif objective == "cost_per_outcome":
            if qual_outcomes <= 0:
                primary_val = None
                primary_status = "unavailable"
            else:
                primary_val = round(spend_usd / qual_outcomes, 2)
        elif objective == "max_confirmed_outcomes":
            primary_val = int(qual_outcomes)
        elif objective == "net_value":
            contrib = None
            if per_ad_contribution_usd and ad_id in per_ad_contribution_usd:
                contrib = per_ad_contribution_usd[ad_id]
            elif outcome_val is not None:
                contrib = outcome_val - incentive_cost
            if contrib is not None:
                primary_val = round(qual_outcomes * contrib - spend_usd, 2)
            else:
                primary_val = None
                primary_status = "unavailable"
        else:
            primary_val = None
            primary_status = "unavailable"

        primary_unit = "count" if objective == "max_confirmed_outcomes" else "USD"

        # Secondary metric
        sec_recs: list[dict[str, Any]] = []
        for d in dels:
            for r in sec_by_del[d["delivery_id"]]:
                if r["metric"] == sec_name:
                    sec_recs.append(r)

        sec_source_ids = [r["report_id"] for r in sec_recs]
        sec_has_pending = any(
            r["numerator"] is None
            or r["denominator"] is None
            or (r.get("settles_on") and r["settles_on"] > as_of)
            for r in sec_recs
        )

        if not sec_recs:
            sec_num = None
            sec_den = None
            sec_val = None
            sec_status = "unavailable"
        elif sec_has_pending:
            sec_num = None
            sec_den = sum(int(r["denominator"]) for r in sec_recs if r["denominator"] is not None)
            sec_val = None
            sec_status = "pending"
        else:
            sec_num = sum(int(r["numerator"]) for r in sec_recs)
            sec_den = sum(int(r["denominator"]) for r in sec_recs)
            if sec_den <= 0:
                sec_val = None
                sec_status = "unavailable"
            else:
                sec_val = round((sec_num / sec_den) * 100.0, 2)
                sec_status = "confirmed"

        meets_limit = (
            _check_secondary_limit(sec_val, sec_op, sec_limit)
            if sec_status == "confirmed"
            else None
        )

        row = {
            "ad_variant_id": ad_id,
            "scope": {"scope_id": scope_id},
            "spend_usd": spend_usd,
            "qualifying_outcomes": qual_outcomes,
            "primary": {
                "name": objective,
                "value": primary_val,
                "unit": primary_unit,
                "status": primary_status,
            },
            "secondary": {
                "name": sec_name,
                "value": sec_val,
                "unit": "percent",
                "status": sec_status,
                "operator": sec_op,
                "limit": sec_limit,
                "meets_limit": meets_limit,
            },
        }
        metrics_rows.append(row)

        enriched[(ad_id, scope_id)] = {
            **row,
            "eligible": int(scope["eligible"]),
            "scope_max_spend_usd": float(scope["max_spend_usd"]) if scope["max_spend_usd"] is not None else None,
            "delivery_ids": delivery_ids,
            "outcome_source_ids": outcome_source_ids,
            "secondary_source_ids": sec_source_ids,
            "sec_num": sec_num,
            "sec_den": sec_den,
            "sec_recs": sec_recs,
            "outcome_recs": outcome_recs,
        }

    return metrics_rows, enriched
