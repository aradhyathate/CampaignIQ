"""Read-only SQLite data client with strict `as_of` temporal cutoff filtering."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import DATASET_DIR


@dataclass
class CaseEvidence:
    """All database records for a single request filtered by `as_of`."""

    case_id: str
    campaign_id: str
    as_of: str
    scopes: list[dict[str, Any]]
    deliveries: list[dict[str, Any]]
    ads: dict[str, dict[str, Any]]
    outcome_reports: list[dict[str, Any]]
    secondary_reports: list[dict[str, Any]]
    ad_limits: list[dict[str, Any]]
    ab_tests: list[dict[str, Any]]
    video_segments: list[dict[str, Any]]


def _connect(db_name: str, dataset_dir: Path = DATASET_DIR) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{dataset_dir / db_name}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


def load_case_evidence(
    case_id: str,
    campaign_id: str,
    as_of: str,
    dataset_dir: Path = DATASET_DIR,
) -> CaseEvidence:
    """Fetch all records for `case_id` & `campaign_id` visible on or before `as_of`."""
    with _connect("case_scopes.sqlite", dataset_dir) as conn:
        scopes = _rows_to_dicts(
            conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ?",
                (case_id,),
            ).fetchall()
        )

    scope_ids = [s["scope_id"] for s in scopes]
    deliveries: list[dict[str, Any]] = []
    if scope_ids:
        placeholders = ",".join("?" for _ in scope_ids)
        with _connect("delivery_report.sqlite", dataset_dir) as conn:
            deliveries = _rows_to_dicts(
                conn.execute(
                    f"""
                    SELECT * FROM delivery_report
                    WHERE scope_id IN ({placeholders})
                      AND delivery_date <= ?
                    """,
                    (*scope_ids, as_of),
                ).fetchall()
            )

    delivery_ids = [d["delivery_id"] for d in deliveries]
    ad_ids = list({d["ad_id"] for d in deliveries})

    # Also load all ads for this campaign_id (including peer ads linked to campaign_id)
    with _connect("ads.sqlite", dataset_dir) as conn:
        if ad_ids:
            ad_ph = ",".join("?" for _ in ad_ids)
            ad_rows = _rows_to_dicts(
                conn.execute(
                    f"SELECT * FROM ads WHERE campaign_id = ? OR ad_id IN ({ad_ph})",
                    (campaign_id, *ad_ids),
                ).fetchall()
            )
        else:
            ad_rows = _rows_to_dicts(
                conn.execute(
                    "SELECT * FROM ads WHERE campaign_id = ?",
                    (campaign_id,),
                ).fetchall()
            )
    ads = {a["ad_id"]: a for a in ad_rows}

    outcome_reports: list[dict[str, Any]] = []
    secondary_reports: list[dict[str, Any]] = []
    video_segments: list[dict[str, Any]] = []
    ab_tests: list[dict[str, Any]] = []

    if delivery_ids:
        del_ph = ",".join("?" for _ in delivery_ids)
        with _connect("outcome_reports.sqlite", dataset_dir) as conn:
            outcome_reports = _rows_to_dicts(
                conn.execute(
                    f"""
                    SELECT * FROM outcome_reports
                    WHERE delivery_id IN ({del_ph})
                      AND reported_on <= ?
                    """,
                    (*delivery_ids, as_of),
                ).fetchall()
            )

        with _connect("secondary_reports.sqlite", dataset_dir) as conn:
            secondary_reports = _rows_to_dicts(
                conn.execute(
                    f"""
                    SELECT * FROM secondary_reports
                    WHERE delivery_id IN ({del_ph})
                      AND reported_on <= ?
                    """,
                    (*delivery_ids, as_of),
                ).fetchall()
            )

        with _connect("video_segment_metrics.sqlite", dataset_dir) as conn:
            video_segments = _rows_to_dicts(
                conn.execute(
                    f"""
                    SELECT * FROM video_segment_metrics
                    WHERE delivery_id IN ({del_ph})
                      AND reported_on <= ?
                    """,
                    (*delivery_ids, as_of),
                ).fetchall()
            )

        with _connect("ab_tests.sqlite", dataset_dir) as conn:
            ab_tests = _rows_to_dicts(
                conn.execute(
                    f"""
                    SELECT * FROM ab_tests
                    WHERE delivery_id IN ({del_ph})
                      AND reported_on <= ?
                    """,
                    (*delivery_ids, as_of),
                ).fetchall()
            )

    ad_limits: list[dict[str, Any]] = []
    if scope_ids:
        with _connect("ad_limits.sqlite", dataset_dir) as conn:
            ad_limits = _rows_to_dicts(
                conn.execute(
                    f"""
                    SELECT * FROM ad_limits
                    WHERE scope_id IN ({placeholders})
                      AND reported_on <= ?
                      AND effective_on <= ?
                    """,
                    (*scope_ids, as_of, as_of),
                ).fetchall()
            )

    return CaseEvidence(
        case_id=case_id,
        campaign_id=campaign_id,
        as_of=as_of,
        scopes=scopes,
        deliveries=deliveries,
        ads=ads,
        outcome_reports=outcome_reports,
        secondary_reports=secondary_reports,
        ad_limits=ad_limits,
        ab_tests=ab_tests,
        video_segments=video_segments,
    )
