"""
feedback_store.py
------------------
Lightweight persistence for the raw correction log (manager-submitted
actuals). This is separate from the model's internal `history`, kept in the
forecaster state, so you have a clean, human-auditable record of exactly
what was reported and when -- useful for a manager dashboard, or for
spotting a manager who's consistently over/under-reporting.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone


class FeedbackStore:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w") as f:
                json.dump([], f)

    def add(self, entry: dict) -> None:
        entries = self.all()
        entry = dict(entry)
        entry["logged_at"] = datetime.now(timezone.utc).isoformat()
        entries.append(entry)
        with open(self.path, "w") as f:
            json.dump(entries, f, indent=2)

    def all(self) -> list[dict]:
        with open(self.path) as f:
            return json.load(f)

    def for_date(self, date: str) -> list[dict]:
        return [e for e in self.all() if e.get("date") == date]
