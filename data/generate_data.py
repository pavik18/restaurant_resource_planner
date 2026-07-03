"""
generate_data.py
-----------------
Generates a synthetic historical dataset for the Restaurant Resource Planning
System so the forecaster has something realistic to learn from.

Produces:
  data/historical_covers.csv   -- hourly covers for ~2 years of service
  data/ingredients.csv         -- recipe usage per cover, shelf life, lead time
  data/staff_roles.csv         -- covers-per-staff ratios by role/station

Run:
  python data/generate_data.py
"""
import csv
import math
import random
from datetime import date, timedelta

random.seed(42)

OUT_DIR = "data"

SERVICE_HOURS = list(range(11, 23))  # 11:00 - 22:00 (12 hourly slots)

DOW_BASE_MULTIPLIER = {
    0: 0.85,  # Mon
    1: 0.85,  # Tue
    2: 0.95,  # Wed
    3: 1.05,  # Thu
    4: 1.35,  # Fri
    5: 1.45,  # Sat
    6: 1.10,  # Sun
}

HOUR_SHAPE = {
    11: 0.35, 12: 0.95, 13: 1.00, 14: 0.40, 15: 0.20,
    16: 0.25, 17: 0.55, 18: 0.95, 19: 1.20, 20: 1.10,
    21: 0.75, 22: 0.35,
}

WEATHER_OPTIONS = ["clear", "cloudy", "rain", "storm"]
WEATHER_WEIGHTS = [0.55, 0.25, 0.15, 0.05]
WEATHER_MULTIPLIER = {"clear": 1.05, "cloudy": 1.00, "rain": 0.80, "storm": 0.55}

# A handful of fixed holidays (month, day) with a demand multiplier
HOLIDAYS = {
    (1, 1): 0.6, (2, 14): 1.6, (5, 12): 1.5, (7, 4): 1.4,
    (10, 31): 1.2, (11, 28): 0.5, (12, 24): 1.3, (12, 25): 0.3, (12, 31): 1.7,
}

BASE_DAILY_COVERS = 260  # roughly, at multiplier == 1 across all hours combined


def is_promo_day(d: date) -> bool:
    # Promotions run the first Tuesday of each month (deterministic + simple)
    return d.weekday() == 1 and 1 <= d.day <= 7


def simulate_day(d: date):
    dow = d.weekday()
    weather = random.choices(WEATHER_OPTIONS, weights=WEATHER_WEIGHTS, k=1)[0]
    holiday_mult = HOLIDAYS.get((d.month, d.day), 1.0)
    is_holiday = (d.month, d.day) in HOLIDAYS
    promo = is_promo_day(d)
    promo_mult = 1.20 if promo else 1.0

    day_mult = (DOW_BASE_MULTIPLIER[dow] * WEATHER_MULTIPLIER[weather]
                * holiday_mult * promo_mult)

    rows = []
    for h in SERVICE_HOURS:
        expected = BASE_DAILY_COVERS * HOUR_SHAPE[h] * day_mult / 12.0 * 12.0
        # HOUR_SHAPE already normalized roughly around 1 avg; scale directly
        expected = BASE_DAILY_COVERS / 12.0 * HOUR_SHAPE[h] * 2.0 * day_mult
        # add Poisson-ish noise
        noise = random.gauss(0, max(1.5, expected * 0.12))
        covers = max(0, round(expected + noise))
        rows.append({
            "date": d.isoformat(),
            "day_of_week": dow,
            "hour": h,
            "weather": weather,
            "is_holiday": int(is_holiday),
            "promo": int(promo),
            "covers": covers,
        })
    return rows


def generate_covers(start: date, days: int):
    all_rows = []
    for i in range(days):
        d = start + timedelta(days=i)
        all_rows.extend(simulate_day(d))
    return all_rows


def write_covers_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "date", "day_of_week", "hour", "weather", "is_holiday", "promo", "covers"
        ])
        writer.writeheader()
        writer.writerows(rows)


INGREDIENTS = [
    # name, unit, usage_per_cover, shelf_life_days, lead_time_days, unit_cost, min_order_unit
    ("chicken_breast_kg", "kg", 0.18, 3, 2, 6.50, 5),
    ("beef_mince_kg", "kg", 0.12, 3, 2, 7.20, 5),
    ("salmon_fillet_kg", "kg", 0.10, 2, 3, 14.00, 3),
    ("romaine_lettuce_kg", "kg", 0.06, 4, 1, 2.10, 2),
    ("tomato_kg", "kg", 0.09, 5, 1, 2.60, 3),
    ("mozzarella_kg", "kg", 0.07, 14, 4, 8.90, 3),
    ("pasta_dry_kg", "kg", 0.14, 365, 7, 1.80, 10),
    ("rice_kg", "kg", 0.10, 365, 7, 1.20, 10),
    ("potato_kg", "kg", 0.20, 21, 2, 1.10, 10),
    ("olive_oil_l", "l", 0.03, 540, 10, 9.50, 5),
    ("garlic_kg", "kg", 0.01, 30, 3, 4.00, 1),
    ("onion_kg", "kg", 0.05, 30, 2, 1.30, 5),
    ("heavy_cream_l", "l", 0.04, 10, 2, 4.50, 3),
    ("butter_kg", "kg", 0.02, 60, 3, 6.80, 2),
    ("eggs_dozen", "dozen", 0.03, 21, 2, 3.20, 2),
    ("basil_kg", "kg", 0.005, 4, 2, 22.00, 0.5),
    ("shrimp_kg", "kg", 0.08, 2, 3, 16.50, 3),
    ("wine_white_l", "l", 0.02, 365, 7, 8.00, 6),
    ("flour_kg", "kg", 0.09, 270, 5, 1.00, 10),
    ("parmesan_kg", "kg", 0.03, 45, 5, 15.00, 2),
]


def write_ingredients_csv(path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ingredient", "unit", "usage_per_cover", "shelf_life_days",
                          "lead_time_days", "unit_cost", "min_order_unit"])
        for row in INGREDIENTS:
            writer.writerow(row)


STAFF_ROLES = [
    # role, station, covers_per_staff_per_hour, min_staff_on_shift
    ("server", "floor", 14, 2),
    ("bartender", "bar", 40, 1),
    ("line_cook", "hot_line", 18, 2),
    ("line_cook", "cold_line", 25, 1),
    ("dishwasher", "dish_pit", 45, 1),
    ("host", "front_of_house", 60, 1),
    ("expo", "pass", 35, 0),
    ("manager", "floor", 999, 1),
]


def write_staff_csv(path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["role", "station", "covers_per_staff_per_hour", "min_staff_on_shift"])
        for row in STAFF_ROLES:
            writer.writerow(row)


if __name__ == "__main__":
    import os
    os.makedirs(OUT_DIR, exist_ok=True)

    start_date = date(2024, 1, 1)
    rows = generate_covers(start_date, 730)  # 2 years
    write_covers_csv(rows, f"{OUT_DIR}/historical_covers.csv")
    write_ingredients_csv(f"{OUT_DIR}/ingredients.csv")
    write_staff_csv(f"{OUT_DIR}/staff_roles.csv")

    print(f"Wrote {len(rows)} hourly rows to {OUT_DIR}/historical_covers.csv")
    print(f"Wrote {len(INGREDIENTS)} ingredients to {OUT_DIR}/ingredients.csv")
    print(f"Wrote {len(STAFF_ROLES)} staff roles to {OUT_DIR}/staff_roles.csv")
