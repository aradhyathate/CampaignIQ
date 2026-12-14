"""Loads and caches campaign brief markdown files indexed by campaign_id."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from config import BRIEFS_DIR


@lru_cache(maxsize=1)
def load_all_briefs(briefs_dir: Path = BRIEFS_DIR) -> dict[str, dict[str, str]]:
    """Return a mapping of campaign_id -> {'path': ..., 'title': ..., 'content': ...}."""
    briefs: dict[str, dict[str, str]] = {}
    if not briefs_dir.exists():
        return briefs

    for md_path in sorted(briefs_dir.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        match = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", text)
        if not match:
            continue
        campaign_id = match.group(1).strip()
        first_line = text.splitlines()[0].lstrip("# ").strip() if text.splitlines() else md_path.stem
        briefs[campaign_id] = {
            "campaign_id": campaign_id,
            "file": md_path.name,
            "title": first_line,
            "content": text,
        }
    return briefs


def get_campaign_brief(campaign_id: str) -> dict[str, str] | None:
    """Retrieve the campaign brief dictionary for a given campaign_id."""
    return load_all_briefs().get(campaign_id)
