"""Constraint-aware deterministic budget allocation optimizer."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from data.db_client import CaseEvidence


def _clean_number(val: float) -> int | float:
    if abs(val - round(val)) < 1e-6:
        return int(round(val))
    return round(val, 2)


def _compute_ad_cap(
    ad_id: str,
    scope_id: str,
    ad_limits: list[dict[str, Any]],
) -> float | None:
    """Return the tightest ad-level USD spend cap for (ad_id, scope_id), or None if uncapped."""
    caps: list[float] = []
    for lim in ad_limits:
        if lim["scope_id"] == scope_id and (lim["ad_id"] == ad_id or lim["ad_id"] is None):
            if lim.get("max_spend_usd") is not None:
                caps.append(float(lim["max_spend_usd"]))

    return min(caps) if caps else None


def optimize_allocations(
    request: dict[str, Any],
    evidence: CaseEvidence,
    enriched_metrics: dict[tuple[str, str], dict[str, Any]],
    min_confirmed_outcomes: int = 1,
    excluded_pairs: set[tuple[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], int | float]:
    """Select the optimal (ad, scope) placements and allocate budget_usd under all caps.

    Rules:
    - Only scopes with eligible == 1 and scope cap > 0 are fundable.
    - Only ad variants with primary.status == 'confirmed' and secondary.meets_limit is True qualify.
    - Respects min_confirmed_outcomes (default 1; higher if question requires e.g. >= 9).
    - Ranks all qualifying (ad, scope) pairs globally by objective efficiency/value and allocates
      up to each pair's ad-level cap and each scope's remaining scope-level cap until budget_usd
      is exhausted (allowing a second-best ad in the same scope if the top ad hits an ad_limit).
    """
    budget = float(request["budget_usd"])
    if budget <= 0:
        return [], 0

    objective = request["objective"]
    excluded = excluded_pairs or set()

    candidates: list[dict[str, Any]] = []
    scope_remaining: dict[str, float | None] = {}

    for (ad_id, scope_id), info in enriched_metrics.items():
        if (ad_id, scope_id) in excluded:
            continue
        if info["eligible"] != 1:
            continue
        if info["primary"]["status"] != "confirmed":
            continue
        if info["secondary"]["meets_limit"] is not True:
            continue
        outcomes = info["qualifying_outcomes"]
        if outcomes is None or outcomes < min_confirmed_outcomes:
            continue

        scope_max = info["scope_max_spend_usd"]
        if scope_max is not None and scope_max <= 0:
            continue
        scope_remaining.setdefault(scope_id, float(scope_max) if scope_max is not None else None)

        ad_cap = _compute_ad_cap(ad_id, scope_id, evidence.ad_limits)
        if ad_cap is not None and ad_cap <= 0:
            continue

        spend = float(info["spend_usd"])
        if spend <= 0:
            continue

        pval = float(info["primary"]["value"])
        if objective == "net_value" and pval <= 0:
            continue

        if objective == "cost_per_outcome":
            score = outcomes / spend
        elif objective == "max_confirmed_outcomes":
            score = outcomes / spend
        elif objective == "net_value":
            score = pval / spend
        else:
            score = 0.0

        candidates.append(
            {
                "ad_id": ad_id,
                "scope_id": scope_id,
                "ad_cap": ad_cap,
                "score": score,
                "primary_val": pval,
                "outcomes": outcomes,
                "spend": spend,
            }
        )

    if objective == "cost_per_outcome":
        candidates.sort(key=lambda c: (-c["score"], -c["outcomes"], c["scope_id"], c["ad_id"]))
    elif objective == "max_confirmed_outcomes":
        candidates.sort(key=lambda c: (-c["outcomes"], -c["score"], c["scope_id"], c["ad_id"]))
    elif objective == "net_value":
        candidates.sort(key=lambda c: (-c["score"], -c["primary_val"], c["scope_id"], c["ad_id"]))

    remaining_budget = budget
    allocations: list[dict[str, Any]] = []
    for cand in candidates:
        if remaining_budget <= 1e-9:
            break
        sid = cand["scope_id"]
        s_rem = scope_remaining.get(sid)
        if s_rem is not None and s_rem <= 1e-9:
            continue

        limits = [remaining_budget]
        if s_rem is not None:
            limits.append(s_rem)
        if cand["ad_cap"] is not None:
            limits.append(cand["ad_cap"])

        alloc = round(min(limits), 2)
        if alloc <= 0:
            continue

        allocations.append(
            {
                "ad_variant_id": cand["ad_id"],
                "scope": {"scope_id": sid},
                "allocation_usd": _clean_number(alloc),
            }
        )
        remaining_budget = round(remaining_budget - alloc, 2)
        if s_rem is not None:
            scope_remaining[sid] = round(s_rem - alloc, 2)

    unallocated = _clean_number(max(0.0, round(budget - sum(a["allocation_usd"] for a in allocations), 2)))
    return allocations, unallocated
