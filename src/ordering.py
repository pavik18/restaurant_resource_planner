"""
ordering.py
-----------
Turns a multi-day covers forecast into ingredient order quantities,
respecting shelf life (don't over-order perishables) and supplier lead
time (orders must cover consumption until the *next* order can possibly
arrive).

Core logic per ingredient
==========================
1. Coverage window: an order placed today arrives after `lead_time_days`.
   It must last until the next reorder opportunity + that reorder's own
   lead time -- but as a practical simplification (and because this is what
   a duty manager actually needs) we assume the restaurant re-orders daily,
   so each order just needs to cover demand from
   (today + lead_time_days) through (today + lead_time_days) i.e. one day
   of arrival, *plus* a safety buffer capped by shelf life.

2. Shelf-life cap: we never order more than `shelf_life_days` worth of
   average usage, because holding more than that guarantees spoilage before
   it can be used (perishables like fish/basil have very short windows).

3. Net against current stock: required = max(0, demand_for_window -
   current_stock).

4. Round up to the supplier's minimum order unit.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class Ingredient:
    name: str
    unit: str
    usage_per_cover: float
    shelf_life_days: int
    lead_time_days: int
    unit_cost: float
    min_order_unit: float


def load_ingredients(path: str) -> list[Ingredient]:
    items = []
    with open(path) as f:
        for row in csv.DictReader(f):
            items.append(Ingredient(
                name=row["ingredient"],
                unit=row["unit"],
                usage_per_cover=float(row["usage_per_cover"]),
                shelf_life_days=int(row["shelf_life_days"]),
                lead_time_days=int(row["lead_time_days"]),
                unit_cost=float(row["unit_cost"]),
                min_order_unit=float(row["min_order_unit"]),
            ))
    return items


class IngredientPlanner:
    def __init__(self, ingredients: list[Ingredient]):
        self.ingredients = ingredients

    def plan_orders(self, daily_covers_forecast: list[float],
                     current_stock: Optional[dict[str, float]] = None,
                     safety_buffer_days: int = 1) -> list[dict]:
        """
        daily_covers_forecast: forecasted total covers for each of the next
            N days, e.g. [180, 210, 240] for tomorrow / day-after / etc.
        current_stock: {ingredient_name: quantity_on_hand}
        Returns a list of order line-items.
        """
        current_stock = current_stock or {}
        orders = []
        for ing in self.ingredients:
            # Coverage window = lead time (days until delivery arrives)
            # plus a small safety buffer, capped by shelf life so we never
            # plan to hold more than the ingredient can survive.
            window_days = min(ing.lead_time_days + safety_buffer_days,
                               max(ing.shelf_life_days, 1),
                               len(daily_covers_forecast) if daily_covers_forecast else 1)
            window_days = max(window_days, 1)

            covers_in_window = sum(daily_covers_forecast[:window_days])
            demand = covers_in_window * ing.usage_per_cover

            on_hand = current_stock.get(ing.name, 0.0)
            required = max(0.0, demand - on_hand)

            # round up to supplier's minimum order increment
            if required > 0 and ing.min_order_unit > 0:
                units = math.ceil(required / ing.min_order_unit)
                order_qty = units * ing.min_order_unit
            else:
                order_qty = 0.0

            orders.append({
                "ingredient": ing.name,
                "unit": ing.unit,
                "coverage_window_days": window_days,
                "forecast_demand": round(demand, 2),
                "current_stock": on_hand,
                "order_quantity": round(order_qty, 2),
                "estimated_cost": round(order_qty * ing.unit_cost, 2),
                "lead_time_days": ing.lead_time_days,
                "shelf_life_days": ing.shelf_life_days,
                "place_order_by": f"T-{ing.lead_time_days}d",
            })
        return orders

    def total_cost(self, orders: list[dict]) -> float:
        return round(sum(o["estimated_cost"] for o in orders), 2)
