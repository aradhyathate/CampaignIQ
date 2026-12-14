"""End-to-end and unit tests against the 37 worked samples and media assets."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.orchestrator import _extract_request_constraints
from agent.verifier import verify_and_repair_row
from config import DATASET_DIR
from data.db_client import load_case_evidence
from data.media_inspector import extract_ad_visuals
from engine.metrics import compute_decision_metrics
from engine.optimizer import optimize_allocations
from evaluation.checks import evaluate_case
from main import run_pipeline


def test_all_37_samples_allocations_and_limits() -> None:
    with open(DATASET_DIR / "sample_marketing_requests.csv", encoding="utf-8") as f:
        sreqs = list(csv.DictReader(f))
    with open(DATASET_DIR / "sample_output.csv", encoding="utf-8") as f:
        souts = {r["case_id"]: r for r in csv.DictReader(f)}

    assert len(sreqs) == 37
    for req in sreqs:
        cid = req["case_id"]
        ev = load_case_evidence(cid, req["campaign_id"], req["as_of"])
        per_ad, min_out = _extract_request_constraints(req["question"])
        dm, enriched = compute_decision_metrics(req, ev, per_ad_contribution_usd=per_ad or None)
        allocs, unalloc = optimize_allocations(req, ev, enriched, min_confirmed_outcomes=min_out)

        gt = souts[cid]
        gt_allocs = json.loads(gt["allocations_json"])
        gt_unalloc = float(gt["unallocated_budget_usd"])

        pred_set = {(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in allocs}
        gt_set = {(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in gt_allocs}
        assert pred_set == gt_set, f"{cid} allocations mismatch: {pred_set} != {gt_set}"
        assert abs(float(unalloc) - gt_unalloc) < 1e-6, f"{cid} unallocated mismatch"


def test_media_inspector_image_and_video() -> None:
    ev = load_case_evidence("case_01", "campaign_03", "2026-06-05")
    ad_13 = ev.ads.get("ad_13")
    assert ad_13 is not None
    visuals = extract_ad_visuals(ad_13, ev.video_segments)
    assert len(visuals) >= 1
    assert all(len(v.jpeg_bytes) > 100 for v in visuals)


def test_verifier_removes_invalid_sources_and_reconciles_budget() -> None:
    req = {
        "case_id": "case_01",
        "campaign_id": "campaign_03",
        "as_of": "2026-06-05",
        "budget_usd": "180.0",
        "objective": "cost_per_outcome",
    }
    ev = load_case_evidence("case_01", "campaign_03", "2026-06-05")
    row, warnings = verify_and_repair_row(
        request=req,
        evidence=ev,
        allocations=[{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}],
        unallocated_budget=100,  # Intentionally wrong (should be 125)
        decision_metrics=[],
        creative_recs=[],
        comparisons=[],
        evidence_refs=[{"source_id": "fake_future_id_999", "detail": "Invalid"}],
        rationale="Test rationale.",
    )
    assert float(row["unallocated_budget_usd"]) == 125.0
    refs = json.loads(row["evidence_refs_json"])
    assert all(r["source_id"] != "fake_future_id_999" for r in refs)
    assert len(warnings) >= 2


def test_offline_pipeline_on_sample_subset(tmp_path: Path) -> None:
    out_csv = tmp_path / "sample_out.csv"
    summary = run_pipeline(
        input_csv=DATASET_DIR / "sample_marketing_requests.csv",
        output_csv=out_csv,
        offline=True,
        limit=5,
        workers=1,
    )
    assert summary["total_requests"] == 5
    with open(DATASET_DIR / "sample_marketing_requests.csv", encoding="utf-8") as f:
        reqs = list(csv.DictReader(f))[:5]
    with open(out_csv, encoding="utf-8") as f:
        rows = {r["case_id"]: r for r in csv.DictReader(f)}
    assert len(rows) == 5
    for req in reqs:
        verdict = evaluate_case(req, rows[req["case_id"]])
        assert verdict.verdict == "PASS", f"{req['case_id']} failed: {verdict.details}"
