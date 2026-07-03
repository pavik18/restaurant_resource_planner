"""
test_convergence.py
--------------------
Demonstrates and verifies the core requirement: "predictions will be wrong
... the system must accept corrections ... and adjust its coefficients over
time until its predictions converge toward accuracy."

We simulate a scenario the original training data never saw: this
particular restaurant's Friday dinner rush is actually 30% busier than the
historical average predicted (e.g. they got written up in a local food
blog). We feed the model ~25 days of manager corrections for Friday 7pm and
check that:

  1. the model's prediction error for that slot shrinks over the course of
     the corrections (proving it learns), and
  2. it converges to within a tight tolerance of the new true rate (proving
     it doesn't just chase noise forever).

Run: python -m pytest tests/test_convergence.py -v
     or: python tests/test_convergence.py
"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.forecaster import CoversForecaster
from src.pipeline import RestaurantPlanner, HISTORICAL_COVERS_PATH


def _fresh_trained_forecaster():
    import csv
    with open(HISTORICAL_COVERS_PATH) as f:
        rows = list(csv.DictReader(f))
    fc = CoversForecaster()
    fc.fit_batch(rows, epochs=6, lr=0.05)
    return fc


def test_prediction_error_shrinks_with_feedback():
    random.seed(7)
    fc = _fresh_trained_forecaster()

    HOUR, DOW, WEATHER = 19, 4, "clear"  # Friday 7pm, clear weather
    baseline_pred = fc.predict_hour(HOUR, DOW, WEATHER)
    true_new_rate = baseline_pred * 1.30  # the "food blog" shock

    errors = []
    for _ in range(25):
        predicted = fc.predict_hour(HOUR, DOW, WEATHER)
        actual = max(0, round(true_new_rate + random.gauss(0, true_new_rate * 0.08)))
        fc.record_correction(
            date="2026-01-01", hour=HOUR, dow=DOW, weather=WEATHER,
            is_holiday=False, is_promo=False, predicted=predicted, actual=actual,
            reason="food blog wrote us up",
        )
        errors.append(abs(actual - predicted) / actual)

    early_mean_err = sum(errors[:5]) / 5
    late_mean_err = sum(errors[-5:]) / 5

    print(f"baseline prediction (pre-shock):  {baseline_pred:.1f}")
    print(f"true new rate (target):           {true_new_rate:.1f}")
    print(f"early mean relative error:        {early_mean_err:.3f}")
    print(f"late mean relative error:         {late_mean_err:.3f}")
    final_pred = fc.predict_hour(HOUR, DOW, WEATHER)
    print(f"final prediction after learning:  {final_pred:.1f}")

    assert late_mean_err < early_mean_err, (
        "Error should shrink as the model absorbs corrections"
    )
    assert late_mean_err < 0.12, (
        "Model should converge to within ~12% of the true new demand rate"
    )


def test_isolated_shock_does_not_bleed_into_other_slots():
    """
    A single bad Friday night at 7pm shouldn't wreck Tuesday lunch
    predictions -- the model should only adjust the coefficients that are
    actually implicated (hour=19, dow=4), not every slot globally.
    """
    # Deliberately use a different weather bucket for the shock than for
    # the slot we're checking isolation against, so the only coefficient
    # the two predictions actually share is the global intercept `mu`.
    fc = _fresh_trained_forecaster()
    tuesday_lunch_before = fc.predict_hour(12, 1, "clear")

    predicted = fc.predict_hour(19, 4, "storm")
    fc.record_correction(
        date="2026-01-02", hour=19, dow=4, weather="storm", is_holiday=False,
        is_promo=False, predicted=predicted, actual=predicted * 3,
        reason="huge unexpected party walk-in despite the storm",
    )

    tuesday_lunch_after = fc.predict_hour(12, 1, "clear")
    drift = abs(tuesday_lunch_after - tuesday_lunch_before) / max(1, tuesday_lunch_before)
    print(f"Tuesday lunch drift after unrelated Friday-night shock: {drift:.4f}")
    assert drift < 0.05, "Unrelated slots should barely move from one correction"


def test_pipeline_end_to_end_smoke():
    """Sanity check the full pipeline runs and returns a well-formed result."""
    from datetime import date
    planner = RestaurantPlanner()
    result = planner.forecast_day(date(2026, 7, 10), weather="clear")
    assert "covers_by_hour" in result
    assert "staff_plan" in result
    assert "ingredient_orders" in result
    assert result["total_covers"] > 0
    assert len(result["ingredient_orders"]) > 0


if __name__ == "__main__":
    test_prediction_error_shrinks_with_feedback()
    test_isolated_shock_does_not_bleed_into_other_slots()
    test_pipeline_end_to_end_smoke()
    print("\nAll convergence tests passed.")
