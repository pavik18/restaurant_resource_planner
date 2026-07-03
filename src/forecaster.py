"""
forecaster.py
-------------
Self-learning hourly covers forecaster.

Model
=====
We model covers in log-space as a sum of additive effects (equivalent to a
multiplicative model in real-space -- the standard approach for demand
forecasting with strong seasonal/categorical structure):

    log(covers + 1) = mu
                       + hour_effect[hour]
                       + dow_effect[day_of_week]
                       + weather_effect[weather]
                       + holiday_effect * is_holiday
                       + promo_effect   * is_promo

Each additive term is a learnable coefficient. Prediction:

    covers_hat = exp(sum of active effects) - 1

Learning (the feedback loop)
=============================
When a manager reports an actual value for a previously-made prediction, we
treat it as a single-example online SGD update in log space:

    error = log(actual + 1) - log(predicted + 1)
    for each active coefficient c:
        c += lr(c) * error

lr(c) decays as 1/sqrt(1 + n_updates[c])  (a standard Adagrad-style adaptive
schedule) so that:
  * coefficients move fast when they've seen little data (fast initial
    convergence), and
  * they stabilize as evidence accumulates (robust to one-off noisy
    corrections like a single rainy night), which is what "converge toward
    accuracy over time" requires.

The mu (global intercept) always updates; it captures overall drift (e.g.
restaurant has gotten busier/quieter than the original training set assumed).

State is fully JSON-serializable so it can be persisted between runs.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Optional


BASE_LR = 0.35  # base learning rate before the 1/sqrt(n) decay

# mu is the global intercept -- it is touched by *every* prediction, so a
# single one-off correction (e.g. one freak Friday night) should not be
# allowed to shift the whole restaurant's baseline. It should only move
# meaningfully once broad, consistent evidence accumulates across many
# different hour/dow/weather buckets. We dampen its effective learning rate
# relative to the specific, localized coefficients (hour/dow/weather/etc).
MU_LR_FACTOR = 0.08


def _default_state() -> dict:
    return {
        "mu": math.log(15.0),  # rough global baseline in log-space
        "hour_effect": {},
        "dow_effect": {},
        "weather_effect": {},
        "holiday_effect": 0.0,
        "promo_effect": 0.0,
        "counts": {},          # per-coefficient update counts, for LR decay
        "history": [],         # list of {date, hour, predicted, actual, error}
    }


class CoversForecaster:
    def __init__(self, state: Optional[dict] = None):
        self.state = state if state is not None else _default_state()

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    @classmethod
    def load(cls, path: str) -> "CoversForecaster":
        if os.path.exists(path):
            with open(path) as f:
                return cls(json.load(f))
        return cls()

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.state, f, indent=2)

    # ------------------------------------------------------------------ #
    # Training from a historical batch (bootstrap, before any live
    # feedback exists). Plain batch SGD over the historical dataset.
    # ------------------------------------------------------------------ #
    def fit_batch(self, rows: list[dict], epochs: int = 6, lr: float = 0.05) -> None:
        for _ in range(epochs):
            for r in rows:
                predicted, keys = self._predict_raw(
                    hour=int(r["hour"]),
                    dow=int(r["day_of_week"]),
                    weather=r["weather"],
                    is_holiday=bool(int(r["is_holiday"])),
                    is_promo=bool(int(r["promo"])),
                )
                actual = float(r["covers"])
                error = math.log(actual + 1) - math.log(predicted + 1)
                self._apply_update(keys, error, lr_override=lr)

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def _get(self, bucket: str, key) -> float:
        return self.state[bucket].get(str(key), 0.0)

    def _predict_raw(self, hour, dow, weather, is_holiday, is_promo):
        """Returns (predicted_covers, active_coefficient_keys)."""
        s = self.state
        keys = [
            ("mu", None),
            ("hour_effect", hour),
            ("dow_effect", dow),
            ("weather_effect", weather),
        ]
        log_pred = s["mu"] + self._get("hour_effect", hour) + \
            self._get("dow_effect", dow) + self._get("weather_effect", weather)
        if is_holiday:
            log_pred += s["holiday_effect"]
            keys.append(("holiday_effect", None))
        if is_promo:
            log_pred += s["promo_effect"]
            keys.append(("promo_effect", None))
        predicted = max(0.0, math.exp(log_pred) - 1)
        return predicted, keys

    def predict_hour(self, hour: int, dow: int, weather: str = "clear",
                      is_holiday: bool = False, is_promo: bool = False) -> float:
        predicted, _ = self._predict_raw(hour, dow, weather, is_holiday, is_promo)
        return round(predicted, 1)

    def predict_day(self, dow: int, weather: str = "clear", is_holiday: bool = False,
                     is_promo: bool = False, hours: Optional[list[int]] = None) -> dict:
        hours = hours or list(range(11, 23))
        return {h: self.predict_hour(h, dow, weather, is_holiday, is_promo) for h in hours}

    # ------------------------------------------------------------------ #
    # Feedback / online learning
    # ------------------------------------------------------------------ #
    def _lr_for(self, bucket: str, key) -> float:
        count_key = f"{bucket}:{key}"
        n = self.state["counts"].get(count_key, 0)
        lr = BASE_LR / math.sqrt(1 + n)
        if bucket == "mu":
            lr *= MU_LR_FACTOR
        return lr

    def _bump_count(self, bucket: str, key) -> None:
        count_key = f"{bucket}:{key}"
        self.state["counts"][count_key] = self.state["counts"].get(count_key, 0) + 1

    def _apply_update(self, keys, error: float, lr_override: Optional[float] = None) -> None:
        s = self.state
        for bucket, key in keys:
            lr = lr_override if lr_override is not None else self._lr_for(bucket, key)
            if key is None:
                s[bucket] = s[bucket] + lr * error
            else:
                cur = self._get(bucket, key)
                s[bucket][str(key)] = cur + lr * error
            if lr_override is None:
                self._bump_count(bucket, key)

    def record_correction(self, *, date: str, hour: int, dow: int, weather: str,
                           is_holiday: bool, is_promo: bool, predicted: float,
                           actual: float, reason: str = "") -> dict:
        """
        Core feedback-loop entry point: a manager reports what really
        happened for a prediction that was made earlier. Updates the model
        coefficients and logs the correction to history.
        """
        _, keys = self._predict_raw(hour, dow, weather, is_holiday, is_promo)
        error = math.log(actual + 1) - math.log(predicted + 1)
        self._apply_update(keys, error)

        record = {
            "date": date, "hour": hour, "dow": dow, "weather": weather,
            "is_holiday": is_holiday, "is_promo": is_promo,
            "predicted": predicted, "actual": actual, "reason": reason,
            "abs_error": round(abs(actual - predicted), 2),
            "pct_error": round(100 * abs(actual - predicted) / max(1, actual), 1),
        }
        self.state["history"].append(record)
        return record

    # ------------------------------------------------------------------ #
    # Diagnostics
    # ------------------------------------------------------------------ #
    def recent_accuracy(self, n: int = 20) -> dict:
        hist = self.state["history"][-n:]
        if not hist:
            return {"n": 0, "mean_pct_error": None}
        mean_pct = sum(h["pct_error"] for h in hist) / len(hist)
        return {"n": len(hist), "mean_pct_error": round(mean_pct, 2)}
