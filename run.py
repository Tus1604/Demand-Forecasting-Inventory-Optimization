"""Run a demand forecast, test inventory policies and save the results."""

import argparse
import os
from pathlib import Path

# Set these before importing packages that use multiple CPU threads.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MPLCONFIGDIR", str(Path(os.getenv("TMPDIR", "/tmp")) / "demand-forecasting-mpl"))

import numpy as np

from data import load_data
from forecasting import fit_models, forecast, metrics, pilot_forecast
from inventory import POLICIES, cost_scenario, reductions, simulate, tune_policy
from reports import save_results, target_checks


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline", "full"), default="offline")
    parser.add_argument("--skus", type=int, default=5100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--m5-zip", type=Path)
    parser.add_argument("--weather-csv", type=Path)
    args = parser.parse_args()

    if args.skus < 10:
        parser.error("--skus must be at least 10")
    if args.mode == "full":
        try:
            import prophet
            import xgboost
        except (ImportError, OSError) as error:
            parser.error(f"Full mode needs XGBoost and Prophet. Install requirements-full.txt. {error}")
    return args


def choose_model(data, start, high_volume, models):
    """Pick the model with the lowest high-volume MAPE on validation."""
    predictions = forecast(data, start, 30, models)
    actual = data.sales[start:start + 30, high_volume]
    scores = {}
    best_model = None
    lowest_error = float("inf")

    for name, predicted in predictions.items():
        score = metrics(actual, predicted[:, high_volume])
        scores[name] = score
        error = score["mape_pct_positive_actuals"]
        if best_model is None:
            best_model = name
        if error is not None and error < lowest_error:
            best_model = name
            lowest_error = error

    return best_model, scores


def evaluate_test(data, start, high_volume, sample_skus, models, mode):
    actual = data.sales[start:start + 30]
    predictions = forecast(data, start, 30, models)
    panel_scores = {}

    for name, predicted in predictions.items():
        panel_scores[name] = {}
        for days in (14, 30):
            panel_scores[name][str(days)] = {
                "all_series": metrics(actual[:days], predicted[:days]),
                "high_volume": metrics(actual[:days, high_volume], predicted[:days, high_volume]),
            }

    sample_predictions = pilot_forecast(data, start, 30, sample_skus, mode)
    for name, predicted in predictions.items():
        sample_predictions[name] = predicted[:, sample_skus]

    sample_scores = {}
    for name, predicted in sample_predictions.items():
        sample_scores[name] = {}
        for days in (14, 30):
            sample_scores[name][str(days)] = metrics(actual[:days, sample_skus], predicted[:days])

    return predictions, panel_scores, sample_scores


def daily_forecasts(data, start, end, model_name, models):
    """Refresh each month and give the simulator an 18-day view every day."""
    refresh_days = 30
    lookahead = 18  # Maximum lead time (8 days) plus maximum order coverage (10).
    forecasts = []
    for month_start in range(start, end, refresh_days):
        month = forecast(data, month_start, refresh_days + lookahead, models)[model_name]
        days_to_use = min(refresh_days, end - month_start)
        for offset in range(days_to_use):
            forecasts.append(month[offset:offset + lookahead])
    return np.array(forecasts, dtype=np.float32)


def validate_inventory(data, start, end, model_name, models, costs):
    forecasts = daily_forecasts(data, start, end, model_name, models)
    actual = data.sales[start:end]
    history = data.sales[:start]
    settings = {}
    for policy in POLICIES:
        best, candidates = tune_policy(actual, forecasts, history, costs, policy)
        settings[policy] = {"selected": best, "grid": candidates}
    return settings


def test_inventory(data, start, model_name, models, costs, settings):
    actual = data.sales[start:]
    history = data.sales[:start]
    forecasts = daily_forecasts(data, start, len(data.sales), model_name, models)

    results = {}
    for policy in POLICIES:
        chosen = settings[policy]["selected"]
        safety = chosen["safety"]
        lot_scale = chosen["lot_scale"]
        # Save SKU-level activity for the forecast-driven policy used in the report.
        if policy == "dynamic":
            results[policy], activity = simulate(
                actual, forecasts, history, costs, policy, safety, lot_scale, export=True,
            )
        else:
            results[policy] = simulate(actual, forecasts, history, costs, policy, safety, lot_scale)
    return results, activity


def date_range(data, first, stop):
    first_day = data.dates[first].date()
    last_day = data.dates[stop - 1].date()
    return [str(first_day), str(last_day)]


def main(args):
    data = load_data(args)
    num_days, num_skus = data.sales.shape
    validation_start = num_days - 150
    test_start = num_days - 90

    # Choose which SKUs to score before looking at validation or test demand.
    earlier_sales = data.sales[validation_start - 90:validation_start]
    ranked_skus = np.argsort(-earlier_sales.mean(axis=0), kind="stable")
    high_volume = ranked_skus[:int(np.ceil(num_skus * 0.20))]
    sample_ranks = np.linspace(0, num_skus - 1, min(12, num_skus), dtype=int)
    sample_skus = ranked_skus[sample_ranks]
    costs = cost_scenario(num_skus, args.seed)

    print(f"Training candidate models on {validation_start} days across {num_skus:,} series", flush=True)
    models = fit_models(data, validation_start, 48, args.mode, args.seed)
    model_name, validation_scores = choose_model(data, validation_start, high_volume, models)
    settings = validate_inventory(data, validation_start, test_start, model_name, models, costs)

    print(f"Refitting the models and comparing the pilot. Selected {model_name}.", flush=True)
    models = fit_models(data, test_start, 48, args.mode, args.seed)
    predictions, test_scores, sample_scores = evaluate_test(
        data, test_start, high_volume, sample_skus, models, args.mode,
    )

    print("Running inventory policies on the same held-out demand.", flush=True)
    inventory, activity = test_inventory(data, test_start, model_name, models, costs, settings)
    savings = reductions(inventory["static"], inventory["dynamic"])
    forecast_score = test_scores[model_name]["30"]["high_volume"]["one_minus_mape_pct"]
    weather_input = None
    if data.weather is not None:
        weather_input = "past-only regional temperature climatology"

    report = {
        "data": data.label,
        "mode": args.mode,
        "seed": args.seed,
        "series": num_skus,
        "days": num_days,
        "training_days_at_final_fit": test_start,
        "training_dates": date_range(data, 0, test_start),
        "validation_dates": date_range(data, validation_start, test_start),
        "forecast_test_dates": date_range(data, test_start, test_start + 30),
        "simulation_test_dates": date_range(data, test_start, num_days),
        "weather_input": weather_input,
        "selection": {
            "model": model_name,
            "metric": "30-day high-volume MAPE, positive actuals",
            "validation_scores": validation_scores,
            "high_volume_series": len(high_volume),
            "high_volume_definition": "top 20% by mean sales over 90 days before validation",
            "pilot_series": data.ids[sample_skus].tolist(),
        },
        "forecast_test": test_scores,
        "pilot_forecast_test": sample_scores,
        "costs_assumed": True,
        "inventory_validation": settings,
        "inventory_test": inventory,
        "inventory_reduction_pct": savings,
        "targets": target_checks(num_skus, forecast_score, savings),
        "reduction_vs_rolling_weekly_pct": reductions(inventory["rolling_weekly"], inventory["dynamic"]),
    }
    save_results(
        args.out, data, test_start, high_volume, predictions[model_name],
        costs["lead_days"], activity, report,
    )


if __name__ == "__main__":
    main(parse_args())
