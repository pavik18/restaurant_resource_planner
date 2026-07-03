#!/usr/bin/env python3
"""
cli.py
------
Command-line interface for the Restaurant Resource Planning System.

Usage:
  # one-time: train the model on the synthetic historical dataset
  python cli.py bootstrap

  # get tomorrow's (or any date's) forecast: covers, staff, orders
  python cli.py forecast --date 2026-07-11 --weather rain --promo

  # feed back what actually happened so the model learns
  python cli.py correct --date 2026-07-11 --hour 19 --predicted 42 \
      --actual 28 --weather rain --reason "storm scared off walk-ins"

  # see how the model's recent accuracy is trending
  python cli.py accuracy --n 30
"""
import argparse
import json
from datetime import date

from src.pipeline import RestaurantPlanner


def cmd_bootstrap(args):
    planner = RestaurantPlanner()
    planner.bootstrap_from_history(epochs=args.epochs, lr=args.lr)
    print("Model trained on historical data and saved to state/model_state.json")


def cmd_forecast(args):
    planner = RestaurantPlanner()
    d = date.fromisoformat(args.date)
    result = planner.forecast_day(
        d, weather=args.weather, is_holiday=args.holiday, is_promo=args.promo,
    )
    print(json.dumps(result, indent=2))


def cmd_correct(args):
    planner = RestaurantPlanner()
    d = date.fromisoformat(args.date)
    record = planner.submit_correction(
        day=d, hour=args.hour, weather=args.weather, is_holiday=args.holiday,
        is_promo=args.promo, predicted=args.predicted, actual=args.actual,
        reason=args.reason or "",
    )
    print("Correction recorded. Model coefficients updated.")
    print(json.dumps(record, indent=2))


def cmd_accuracy(args):
    planner = RestaurantPlanner()
    print(json.dumps(planner.accuracy_report(n=args.n), indent=2))


def main():
    parser = argparse.ArgumentParser(description="Restaurant Resource Planning System")
    sub = parser.add_subparsers(dest="command", required=True)

    p_boot = sub.add_parser("bootstrap", help="Train the model on historical data")
    p_boot.add_argument("--epochs", type=int, default=6)
    p_boot.add_argument("--lr", type=float, default=0.05)
    p_boot.set_defaults(func=cmd_bootstrap)

    p_fore = sub.add_parser("forecast", help="Forecast covers/staff/orders for a date")
    p_fore.add_argument("--date", required=True, help="YYYY-MM-DD")
    p_fore.add_argument("--weather", default="clear",
                         choices=["clear", "cloudy", "rain", "storm"])
    p_fore.add_argument("--holiday", action="store_true")
    p_fore.add_argument("--promo", action="store_true")
    p_fore.set_defaults(func=cmd_forecast)

    p_corr = sub.add_parser("correct", help="Submit a manager correction")
    p_corr.add_argument("--date", required=True)
    p_corr.add_argument("--hour", type=int, required=True)
    p_corr.add_argument("--predicted", type=float, required=True)
    p_corr.add_argument("--actual", type=float, required=True)
    p_corr.add_argument("--weather", default="clear",
                         choices=["clear", "cloudy", "rain", "storm"])
    p_corr.add_argument("--holiday", action="store_true")
    p_corr.add_argument("--promo", action="store_true")
    p_corr.add_argument("--reason", default="")
    p_corr.set_defaults(func=cmd_correct)

    p_acc = sub.add_parser("accuracy", help="Recent prediction accuracy")
    p_acc.add_argument("--n", type=int, default=20)
    p_acc.set_defaults(func=cmd_accuracy)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
