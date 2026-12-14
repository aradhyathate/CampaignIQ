"""Structured output schemas and concise prompts for Gemini reasoning."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class CreativeRecommendation(BaseModel):
    ad_variant_id: str | None = Field(description="Ad variant ID (e.g. 'ad_13') or null for a brand-new creative brief.")
    element: str = Field(description="Part of creative to keep, edit, or create (e.g. 'video opening', 'primary copy', 'image').")
    proposed_change: str = Field(description="Specific actionable creative edit or brief.")
    reference: str | None = Field(default=None, description="Exact timestamp (e.g. '00:03–00:04'), image detail, or copy line.")
    reason: str | None = Field(default=None, description="Why this change is supported by the evidence.")
    source_id: str | None = Field(default=None, description="Supporting source_id (e.g. 'video-segment_02', 'ad_13').")


class ComparisonEntry(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = Field(default=None, description="Recorded comparison_id for analyzed tests, or null for proposed tests.")
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = Field(default=None, description="Required when status=='analyzed': what the test showed, metrics, and limit pass/fail.")
    decision_rule: str | None = Field(default=None, description="Required when status=='proposed': exact condition to switch.")
    estimated_cost_usd: float | None = Field(default=None, description="Only when request gives test prices.")
    available_for_test_usd: float | None = Field(default=None, description="Budget left after rollout, only when request gives test prices.")
    fits_budget: bool | None = Field(default=None, description="Only when request gives test prices.")
    fits_deadline: bool | None = Field(default=None, description="Only when request gives a test result deadline.")


class EvidenceRef(BaseModel):
    source_id: str = Field(description="Exact ID from evidence (e.g. case_01, scope_29, outcome-report_02, secondary-report_01, delivery_04, ab-test_01, video-segment_02, ad_13).")
    detail: str = Field(description="Concise fact supported by this source.")


class AgentSynthesisOutput(BaseModel):
    creative_recommendations: list[CreativeRecommendation] = Field(default_factory=list)
    comparisons: list[ComparisonEntry] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    rationale: str = Field(description="Concise 2-4 sentence explanation directly answering the client question, budget, objective, and secondary limit.")


SYSTEM_PROMPT = """You are a senior marketing analytics strategist for an agency.
You are given pre-verified deterministic metrics, optimal budget allocations, A/B test summaries, ad copy, and (when relevant) extracted ad images/video frames.

STRICT RULES:
1. NEVER invent numbers, IDs, or dates. Use ONLY facts from the provided JSON context and attached visuals.
2. Respect the `as_of` cutoff: pending reports cannot justify funding today.
3. Only populate `creative_recommendations` when the question asks for a creative edit, new creative, timestamp, copy/visual check, or follow-up test idea. Otherwise return [].
4. For `comparisons`:
   - ONLY use `status="analyzed"` when `ab_test_summaries` in the context contains a recorded `comparison_id` (use that exact `comparison_id`, e.g. `ab-test_01`). NEVER invent a `comparison_id` or set `status="analyzed"` when `ab_test_summaries` is empty.
   - Use `status="proposed"` (with `comparison_id=null` and a concrete `decision_rule`) when the question asks what to test next or when more evidence is needed. Only include `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` if the question specifies test prices or a test result deadline.
5. In `rationale`, directly answer every specific calculation or stress-test asked in `question` (e.g., claims per $100, extra-failure tolerance, pending variant comparison, benchmark validity) in 2-4 crisp sentences.
6. In `evidence_refs`, cite ONLY actual database IDs (`case_XX`, `scope_XX`, `delivery_XX`, `outcome-report_XX`, `secondary-report_XX`, `ad-limit_XX`, `ab-test_XX`, `video-segment_XX`, `ad_XX`). NEVER use JSON field names like `computed_decision_metrics` or `computed_allocations` as `source_id`.
"""
