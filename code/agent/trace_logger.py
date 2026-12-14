"""Per-case trace logger and token/cost telemetry tracker."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DEFAULT_PRICING_PER_1M, MODEL_PRICING_PER_1M, TRACES_DIR


@dataclass
class ModelCallRecord:
    case_id: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_sec: float
    success: bool
    error: str | None = None


class TraceLogger:
    """Thread-safe logger for per-case agent traces and aggregate token/cost usage."""

    def __init__(self, traces_dir: Path = TRACES_DIR) -> None:
        self.traces_dir = traces_dir
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.calls: list[ModelCallRecord] = []

    def record_call(self, rec: ModelCallRecord) -> None:
        with self._lock:
            self.calls.append(rec)

    def save_case_trace(self, case_id: str, trace_payload: dict[str, Any]) -> None:
        trace_path = self.traces_dir / f"{case_id}.json"
        trace_path.write_text(
            json.dumps(trace_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def summarize_usage(self, total_requests: int) -> dict[str, Any]:
        with self._lock:
            calls_copy = list(self.calls)

        by_model: dict[str, dict[str, Any]] = {}
        total_in = 0
        total_out = 0
        total_cost = 0.0

        for c in calls_copy:
            bucket = by_model.setdefault(
                c.model,
                {
                    "model": c.model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            pricing = MODEL_PRICING_PER_1M.get(c.model, DEFAULT_PRICING_PER_1M)
            cost = (c.input_tokens / 1_000_000.0) * pricing["input"] + (
                c.output_tokens / 1_000_000.0
            ) * pricing["output"]

            bucket["calls"] += 1
            bucket["input_tokens"] += c.input_tokens
            bucket["output_tokens"] += c.output_tokens
            bucket["total_tokens"] += c.input_tokens + c.output_tokens
            bucket["estimated_cost_usd"] += cost

            total_in += c.input_tokens
            total_out += c.output_tokens
            total_cost += cost

        total_tokens = total_in + total_out
        denom = max(1, total_requests)
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_requests": total_requests,
            "total_calls": len(calls_copy),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_tokens,
            "avg_tokens_per_request": round(total_tokens / denom, 2),
            "estimated_total_cost_usd": round(total_cost, 6),
            "estimated_cost_per_request_usd": round(total_cost / denom, 6),
            "by_model": list(by_model.values()),
        }
