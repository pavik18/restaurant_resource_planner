"""
staffing.py
-----------
Turns an hourly covers forecast into a staffing plan by role/station.

Approach: each role/station has a "covers per staff member per hour" ratio
(e.g. one server can comfortably handle ~14 covers/hour) plus a minimum
staff-on-shift floor (you never run a hot line with 0 cooks just because
it's a slow Tuesday at 3pm). Required staff per hour = ceil(covers / ratio),
floored at the minimum. We then collapse hour-by-hour headcounts into
practical shift blocks (nobody schedules someone for a single hour).
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class RoleConfig:
    role: str
    station: str
    covers_per_staff_per_hour: float
    min_staff_on_shift: int


def load_staff_roles(path: str) -> list[RoleConfig]:
    roles = []
    with open(path) as f:
        for row in csv.DictReader(f):
            roles.append(RoleConfig(
                role=row["role"],
                station=row["station"],
                covers_per_staff_per_hour=float(row["covers_per_staff_per_hour"]),
                min_staff_on_shift=int(row["min_staff_on_shift"]),
            ))
    return roles


class StaffPlanner:
    def __init__(self, roles: list[RoleConfig]):
        self.roles = roles

    def hourly_headcount(self, covers_by_hour: dict[int, float]) -> dict[str, dict[int, int]]:
        """Returns {role|station: {hour: headcount}}."""
        plan: dict[str, dict[int, int]] = {}
        active_hours = [h for h, c in covers_by_hour.items() if c > 0]
        for role in self.roles:
            key = f"{role.role} ({role.station})"
            plan[key] = {}
            for hour, covers in covers_by_hour.items():
                if hour not in active_hours:
                    plan[key][hour] = 0
                    continue
                need = math.ceil(covers / role.covers_per_staff_per_hour) if covers > 0 else 0
                need = max(need, role.min_staff_on_shift if covers > 0 else 0)
                plan[key][hour] = need
        return plan

    def shift_blocks(self, covers_by_hour: dict[int, float],
                      block_size: int = 4) -> dict[str, list[dict]]:
        """
        Collapses hourly headcounts into contiguous shift blocks of
        `block_size` hours, taking the max headcount needed within each
        block (so the block is never understaffed for its peak hour).
        """
        hourly = self.hourly_headcount(covers_by_hour)
        hours_sorted = sorted(covers_by_hour.keys())
        blocks = []
        for i in range(0, len(hours_sorted), block_size):
            blocks.append(hours_sorted[i:i + block_size])

        result: dict[str, list[dict]] = {}
        for key, per_hour in hourly.items():
            role_blocks = []
            for block in blocks:
                if not block:
                    continue
                max_need = max(per_hour[h] for h in block)
                if max_need == 0:
                    continue
                role_blocks.append({
                    "start": f"{block[0]:02d}:00",
                    "end": f"{block[-1] + 1:02d}:00",
                    "staff_needed": max_need,
                })
            if role_blocks:
                result[key] = role_blocks
        return result

    def total_labor_hours(self, covers_by_hour: dict[int, float]) -> float:
        hourly = self.hourly_headcount(covers_by_hour)
        return sum(sum(per_hour.values()) for per_hour in hourly.values())
