"""Configuration and model pricing settings for the Orchestrate agent."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve repository and code directories
CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
MEDIA_DIR = DATASET_DIR / "media"
EVALUATION_DIR = CODE_DIR / "evaluation"
TRACES_DIR = EVALUATION_DIR / "traces"

# Load .env from code/ or repo root if present
load_dotenv(CODE_DIR / ".env")
load_dotenv(REPO_ROOT / ".env")

GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL_FAST: str = os.environ.get("GEMINI_MODEL_FAST", "gemini-3.5-flash-lite").strip()
GEMINI_MODEL_REASONING: str = os.environ.get("GEMINI_MODEL_REASONING", "gemini-3.5-flash").strip()

MAX_WORKERS: int = int(os.environ.get("MAX_WORKERS", "4"))
REQUEST_TIMEOUT_SEC: int = int(os.environ.get("REQUEST_TIMEOUT_SEC", "60"))

# Approximate USD per 1M tokens for usage_report.md cost estimation
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-3.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
}
DEFAULT_PRICING_PER_1M: dict[str, float] = {"input": 0.30, "output": 1.20}
