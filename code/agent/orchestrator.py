"""Per-case Gemini orchestrator combining deterministic engines with multimodal LLM reasoning."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from google import genai
from google.genai import types

from agent.prompts import SYSTEM_PROMPT, AgentSynthesisOutput
from agent.trace_logger import ModelCallRecord, TraceLogger
from agent.verifier import verify_and_repair_row
from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL_FAST,
    GEMINI_MODEL_REASONING,
    REQUEST_TIMEOUT_SEC,
)
from data.brief_loader import get_campaign_brief
from data.db_client import CaseEvidence, load_case_evidence
from data.media_inspector import ExtractedVisual, extract_ad_visuals
from engine.ab_analyzer import analyze_completed_ab_tests
from engine.metrics import compute_decision_metrics
from engine.optimizer import optimize_allocations


_CREATIVE_KEYWORDS = re.compile(
    r"\b(video|opening|shot|timestamp|frame|image|photo|still|copy|headline|cta|creative|edit|make|brief|test next|propose|a/b)\b",
    re.I,
)


def _extract_request_constraints(question: str) -> tuple[dict[str, float], int]:
    """Extract deterministic per-ad contributions and minimum outcome thresholds from question text."""
    per_ad: dict[str, float] = {}
    for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s+(?:per qualifying unit\s+)?for\s+(ad_\d+)", question):
        per_ad[m.group(2)] = float(m.group(1))

    min_outcomes = 1
    m_min = re.search(r"at least\s+(\d+)\s+confirmed outcomes", question, re.I)
    if m_min:
        min_outcomes = int(m_min.group(1))

    return per_ad, min_outcomes


def _needs_multimodal(question: str, evidence: CaseEvidence) -> bool:
    if evidence.video_segments:
        return True
    if evidence.ab_tests:
        return True
    return bool(_CREATIVE_KEYWORDS.search(question))


def _build_compact_context(
    request: dict[str, Any],
    brief: dict[str, str] | None,
    evidence: CaseEvidence,
    decision_metrics: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    unallocated: int | float,
    ab_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a token-efficient JSON context containing only verified facts."""
    scope_map = {s["scope_id"]: s for s in evidence.scopes}
    relevant_scopes = [
        {
            "scope_id": s["scope_id"],
            "country": s["country"],
            "region": s["region"],
            "audience": s["audience"],
            "platform": s["platform"],
            "channel": s["channel"],
            "device": s["device"],
            "os": s["os"],
            "language": s["language"],
            "eligible": s["eligible"],
            "max_spend_usd": s["max_spend_usd"],
        }
        for s in evidence.scopes
    ]

    relevant_ads = [
        {
            "ad_id": a["ad_id"],
            "ad_source": a["ad_source"],
            "brand": a["brand"],
            "ad_copy": a["ad_copy"],
            "cta": a["cta"],
            "media_path": a["media_path"],
        }
        for a in evidence.ads.values()
    ]

    deliveries_compact = [
        {
            "delivery_id": d["delivery_id"],
            "ad_id": d["ad_id"],
            "scope_id": d["scope_id"],
            "delivery_date": d["delivery_date"],
            "spend_usd": d["spend_usd"],
            "impressions": d["impressions"],
            "clicks": d["clicks"],
            "video_starts": d["video_starts"],
            "region": scope_map.get(d["scope_id"], {}).get("region"),
        }
        for d in evidence.deliveries
    ]

    return {
        "request": request,
        "campaign_brief": brief["content"] if brief else None,
        "scopes": relevant_scopes,
        "ads": relevant_ads,
        "deliveries": deliveries_compact,
        "ad_limits": evidence.ad_limits,
        "video_segment_metrics": evidence.video_segments,
        "ab_test_summaries": ab_summaries,
        "computed_decision_metrics": decision_metrics,
        "computed_allocations": allocations,
        "computed_unallocated_budget_usd": unallocated,
        "available_outcome_report_ids": [
            {"report_id": r["report_id"], "delivery_id": r["delivery_id"], "stage": r["stage"], "count": r["count"], "settles_on": r["settles_on"]}
            for r in evidence.outcome_reports
            if r["stage"] == "outcome"
        ],
        "available_secondary_report_ids": [
            {"report_id": r["report_id"], "delivery_id": r["delivery_id"], "metric": r["metric"], "numerator": r["numerator"], "denominator": r["denominator"], "settles_on": r["settles_on"]}
            for r in evidence.secondary_reports
            if r["metric"] == request["secondary_metric"]
        ],
    }


def _deterministic_fallback(
    request: dict[str, Any],
    evidence: CaseEvidence,
    allocations: list[dict[str, Any]],
    unallocated: int | float,
    ab_summaries: list[dict[str, Any]],
) -> AgentSynthesisOutput:
    """Offline fallback when GEMINI_API_KEY is not configured or API fails."""
    comps: list[dict[str, Any]] = []
    for ab in ab_summaries:
        arm_texts = []
        for a in ab["arm_summaries"]:
            arm_texts.append(
                f"{a['arm_id']} ({','.join(a['ad_ids'])}): CPO=${a['cost_per_outcome']}, "
                f"secondary={a['secondary_pct']}% (meets={a['meets_limit']})"
            )
        comps.append(
            {
                "status": "analyzed",
                "comparison_id": ab["comparison_id"],
                "arms": ab["arms"],
                "varied": ab["changed_elements"],
                "held_fixed": ab["held_fixed"],
                "finding": "; ".join(arm_texts),
            }
        )

    if allocations:
        funded_desc = ", ".join(
            f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})"
            for a in allocations
        )
        rationale = (
            f"Allocated budget to {funded_desc} based on confirmed {request['objective']} "
            f"within the {request['secondary_metric']} {request['secondary_operator']} "
            f"{request['secondary_limit_pct']}% limit as of {request['as_of']}. "
            f"Remaining unallocated budget: ${unallocated}."
        )
    else:
        rationale = (
            f"No eligible placements met all constraints as of {request['as_of']}; "
            f"leaving ${unallocated} unallocated."
        )

    return AgentSynthesisOutput(
        creative_recommendations=[],
        comparisons=comps,  # type: ignore[arg-type]
        evidence_refs=[],
        rationale=rationale,
    )


class CampaignAgent:
    """Orchestrates deterministic computation + Gemini multimodal synthesis."""

    def __init__(self, trace_logger: TraceLogger, offline: bool = False) -> None:
        self.trace_logger = trace_logger
        self.offline = offline or (not GEMINI_API_KEY)
        self.client = (
            genai.Client(api_key=GEMINI_API_KEY)
            if not self.offline
            else None
        )

    def _call_gemini(
        self,
        case_id: str,
        model: str,
        prompt_text: str,
        visuals: list[ExtractedVisual],
    ) -> AgentSynthesisOutput | None:
        if self.client is None:
            return None

        contents: list[Any] = [prompt_text]
        for vis in visuals[:6]:
            contents.append(f"[Visual: {vis.label}]")
            contents.append(types.Part.from_bytes(data=vis.jpeg_bytes, mime_type="image/jpeg"))

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=AgentSynthesisOutput,
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_SEC * 1000),
        )

        delay = 1.5
        for attempt in range(3):
            t0 = time.perf_counter()
            try:
                resp = self.client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                latency = round(time.perf_counter() - t0, 3)
                usage = getattr(resp, "usage_metadata", None)
                in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

                self.trace_logger.record_call(
                    ModelCallRecord(
                        case_id=case_id,
                        model=model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        latency_sec=latency,
                        success=True,
                    )
                )
                if resp.parsed is not None:
                    return resp.parsed
                return AgentSynthesisOutput.model_validate_json(resp.text)
            except Exception as exc:
                latency = round(time.perf_counter() - t0, 3)
                self.trace_logger.record_call(
                    ModelCallRecord(
                        case_id=case_id,
                        model=model,
                        input_tokens=0,
                        output_tokens=0,
                        latency_sec=latency,
                        success=False,
                        error=str(exc),
                    )
                )
                if attempt < 2:
                    time.sleep(delay)
                    delay *= 2
        return None

    def process_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Run end-to-end retrieval, optimization, Gemini synthesis, and verification for one case."""
        case_id = request["case_id"]
        campaign_id = request["campaign_id"]
        as_of = request["as_of"]

        evidence = load_case_evidence(case_id, campaign_id, as_of)
        brief = get_campaign_brief(campaign_id)
        per_ad_contrib, min_outcomes = _extract_request_constraints(request["question"])

        decision_metrics, enriched = compute_decision_metrics(
            request, evidence, per_ad_contribution_usd=per_ad_contrib or None
        )
        allocations, unallocated = optimize_allocations(
            request, evidence, enriched, min_confirmed_outcomes=min_outcomes
        )
        ab_summaries = analyze_completed_ab_tests(request, evidence)

        use_multimodal = _needs_multimodal(request["question"], evidence)
        visuals: list[ExtractedVisual] = []
        if use_multimodal and not self.offline:
            # Extract visuals for funded ads, ab_test ads, or ads with video_segment_metrics
            seg_by_del: dict[str, list[dict[str, Any]]] = {}
            for seg in evidence.video_segments:
                seg_by_del.setdefault(seg["delivery_id"], []).append(seg)
            del_by_ad: dict[str, list[str]] = {}
            for d in evidence.deliveries:
                del_by_ad.setdefault(d["ad_id"], []).append(d["delivery_id"])

            priority_ads = {a["ad_variant_id"] for a in allocations}
            for ab in ab_summaries:
                for arm in ab["arm_summaries"]:
                    priority_ads.update(arm["ad_ids"])
            if not priority_ads:
                priority_ads = set(list(evidence.ads.keys())[:3])

            for ad_id in sorted(priority_ads):
                ad = evidence.ads.get(ad_id)
                if not ad:
                    continue
                ad_segs = [s for did in del_by_ad.get(ad_id, []) for s in seg_by_del.get(did, [])]
                visuals.extend(extract_ad_visuals(ad, ad_segs))

        context_payload = _build_compact_context(
            request, brief, evidence, decision_metrics, allocations, unallocated, ab_summaries
        )

        model = GEMINI_MODEL_REASONING if (use_multimodal and (visuals or ab_summaries)) else GEMINI_MODEL_FAST
        prompt_text = (
            "Analyze the verified campaign evidence below and produce the structured JSON output.\n\n"
            + json.dumps(context_payload, ensure_ascii=False)
        )

        synthesis = None if self.offline else self._call_gemini(case_id, model, prompt_text, visuals)
        if synthesis is None and not self.offline and model != GEMINI_MODEL_FAST:
            model = GEMINI_MODEL_FAST
            synthesis = self._call_gemini(case_id, model, prompt_text, visuals)
        used_fallback = synthesis is None
        if synthesis is None:
            synthesis = _deterministic_fallback(request, evidence, allocations, unallocated, ab_summaries)

        row, warnings = verify_and_repair_row(
            request=request,
            evidence=evidence,
            allocations=allocations,
            unallocated_budget=unallocated,
            decision_metrics=decision_metrics,
            creative_recs=[c.model_dump() for c in synthesis.creative_recommendations],
            comparisons=[c.model_dump() for c in synthesis.comparisons],
            evidence_refs=[e.model_dump() for e in synthesis.evidence_refs],
            rationale=synthesis.rationale,
        )

        self.trace_logger.save_case_trace(
            case_id,
            {
                "case_id": case_id,
                "campaign_id": campaign_id,
                "as_of": as_of,
                "model_used": "deterministic_fallback" if used_fallback else model,
                "multimodal_frames_attached": len(visuals),
                "warnings": warnings,
                "output_row": row,
            },
        )
        return row
