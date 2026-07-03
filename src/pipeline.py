"""
pipeline.py
-----------
Orchestrates the three predictions the system owes the business for any
upcoming day:
  1. covers by hour
  2. staff schedule by role/station
  3. ingredient order quantities

and exposes the single feedback entry point managers use to correct
predictions after the fact.
"""
from __future__ import annotations

import os
from datetime import date as date_cls
from datetime import datetime

from .forecaster import CoversForecaster
from .staffing import StaffPlanner, load_staff_roles
from .ordering import IngredientPlanner, load_ingredients
from .feedback_store import FeedbackStore

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_STATE_PATH = os.path.join(BASE_DIR, "state", "model_state.json")
FEEDBACK_LOG_PATH = os.path.join(BASE_DIR, "state", "feedback_log.json")
STAFF_ROLES_PATH = os.path.join(BASE_DIR, "data", "staff_roles.csv")
INGREDIENTS_PATH = os.path.join(BASE_DIR, "data", "ingredients.csv")
HISTORICAL_COVERS_PATH = os.path.join(BASE_DIR, "data", "historical_covers.csv")


class RestaurantPlanner:
    def __init__(self):
        self.forecaster = CoversForecaster.load(MODEL_STATE_PATH)
        self.staff_planner = StaffPlanner(load_staff_roles(STAFF_ROLES_PATH))
        self.ingredient_planner = IngredientPlanner(load_ingredients(INGREDIENTS_PATH))
        self.feedback_store = FeedbackStore(FEEDBACK_LOG_PATH)

    # ------------------------------------------------------------------ #
    def bootstrap_from_history(self, epochs: int = 6, lr: float = 0.05) -> None:
        """One-time (or re-runnable) batch training from historical_covers.csv."""
        import csv
        rows = []
        with open(HISTORICAL_COVERS_PATH) as f:
            rows = list(csv.DictReader(f))
        self.forecaster.fit_batch(rows, epochs=epochs, lr=lr)
        self.forecaster.save(MODEL_STATE_PATH)

    # ------------------------------------------------------------------ #
    def forecast_day(self, day: date_cls, weather: str = "clear",
                      is_holiday: bool = False, is_promo: bool = False,
                      current_stock: dict[str, float] | None = None,
                      future_daily_covers_for_ordering: list[float] | None = None) -> dict:
        """
        Produces the full trio of predictions for a single upcoming day.

        `future_daily_covers_for_ordering`, if provided, should be total
        daily covers for the next few days (today + N) so the ingredient
        planner can size orders against lead time correctly. If omitted,
        we estimate it by repeating today's forecasted total.
        """
        dow = day.weekday()
        covers_by_hour = self.forecaster.predict_day(
            dow=dow, weather=weather, is_holiday=is_holiday, is_promo=is_promo
        )
        total_covers_today = sum(covers_by_hour.values())

        if future_daily_covers_for_ordering is None:
            future_daily_covers_for_ordering = [total_covers_today] * 7

        staff_plan = self.staff_planner.shift_blocks(covers_by_hour)
        orders = self.ingredient_planner.plan_orders(
            future_daily_covers_for_ordering, current_stock=current_stock
        )

        return {
            "date": day.isoformat(),
            "day_of_week": dow,
            "weather": weather,
            "is_holiday": is_holiday,
            "is_promo": is_promo,
            "covers_by_hour": covers_by_hour,
            "total_covers": round(total_covers_today, 1),
            "staff_plan": staff_plan,
            "total_labor_hours": self.staff_planner.total_labor_hours(covers_by_hour),
            "ingredient_orders": orders,
            "total_ingredient_cost": self.ingredient_planner.total_cost(orders),
        }

    # ------------------------------------------------------------------ #
    def submit_correction(self, *, day: date_cls, hour: int, weather: str,
                           is_holiday: bool, is_promo: bool, predicted: float,
                           actual: float, reason: str = "") -> dict:
        """
        The feedback loop entry point: "you predicted 120 covers, we
        actually got 85 because of rain."
        """
        record = self.forecaster.record_correction(
            date=day.isoformat(), hour=hour, dow=day.weekday(), weather=weather,
            is_holiday=is_holiday, is_promo=is_promo, predicted=predicted,
            actual=actual, reason=reason,
        )
        self.forecaster.save(MODEL_STATE_PATH)
        self.feedback_store.add(record)
        return record

    def accuracy_report(self, n: int = 20) -> dict:
        return self.forecaster.recent_accuracy(n)
