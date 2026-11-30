"""Run the benchmark, simulate reorder decisions, and export inspectable results."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MPLCONFIGDIR", str(Path(os.getenv("TMPDIR", "/tmp")) / "demand-forecasting-mpl"))

import numpy as np
import pandas as pd

from data import load_panel
from forecasting import fit_models, forecast, metrics, pilot_forecast
from inventory import cost_scenario, reductions, simulate, tune_policy
from plots import plots


def rolling_forecasts(panel, start, stop, model_name, models):
    lookahead = 18  # Longest lookahead needed by a lead time plus order coverage.
    refresh = 30
    result = []
    for cut in range(start, stop, refresh):
        block = forecast(panel, cut, refresh + lookahead, models)[model_name]
        # Use one monthly forecast vintage until it is time to issue the next one.
        for offset in range(min(refresh, stop - cut)):
            result.append(block[offset:offset + lookahead])
    return np.stack(result).astype(np.float32)


def dates_for(panel, start, stop):
    return [str(panel.dates[start].date()), str(panel.dates[stop - 1].date())]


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
            parser.error(f"Full mode requires importable XGBoost and Prophet: {error}")
    return args


def run(args):
    panel = load_panel(args)
    n_days, n_skus = panel.sales.shape
    validation_start = n_days - 150
    test_start = n_days - 90
    test = panel.sales[test_start:]
    prior_volume = panel.sales[validation_start - 90:validation_start].mean(axis=0)
    ordered = np.argsort(-prior_volume, kind="stable")
    high = ordered[:int(np.ceil(n_skus * 0.20))]
    pilot = ordered[np.linspace(0, n_skus - 1, min(12, n_skus), dtype=int)]

    print(f"Training candidate models on {validation_start} days across {n_skus:,} series", flush=True)
    models = fit_models(panel, validation_start, 48, args.mode, args.seed)
    validation_predictions = forecast(panel, validation_start, 30, models)
    validation_actual = panel.sales[validation_start:validation_start + 30]
    validation_metrics = {name: metrics(validation_actual[:, high], values[:, high])
                          for name, values in validation_predictions.items()}
    chosen = min(validation_metrics, key=lambda name: (
        validation_metrics[name]["mape_pct_positive_actuals"]
        if validation_metrics[name]["mape_pct_positive_actuals"] is not None else np.inf
    ))
    costs = cost_scenario(n_skus, args.seed)
    validation_forecasts = rolling_forecasts(panel, validation_start, test_start, chosen, models)
    tuning = {}
    for policy in ("static", "rolling_weekly", "dynamic"):
        best, evaluated = tune_policy(panel.sales[validation_start:test_start],
                                     validation_forecasts, panel.sales[:validation_start], costs, policy)
        tuning[policy] = {"selected": best, "grid": evaluated}
    del validation_forecasts

    print(f"Refitting the global models and comparing the pilot. Selected {chosen}.", flush=True)
    models = fit_models(panel, test_start, 48, args.mode, args.seed)
    test_predictions = forecast(panel, test_start, 30, models)
    test_scores = {name: {
        str(h): {"all_series": metrics(test[:h], values[:h]),
                 "high_volume": metrics(test[:h, high], values[:h, high])}
        for h in (14, 30)
    } for name, values in test_predictions.items()}
    pilot_predictions = {name: values[:, pilot] for name, values in test_predictions.items()}
    pilot_predictions.update(pilot_forecast(panel, test_start, 30, pilot, args.mode))
    pilot_scores = {name: {str(h): metrics(test[:h, pilot], values[:h]) for h in (14, 30)}
                    for name, values in pilot_predictions.items()}

    print("Running inventory policies on the same held-out demand.", flush=True)
    test_forecasts = rolling_forecasts(panel, test_start, n_days, chosen, models)
    simulation, traces = {}, {}
    for policy, details in tuning.items():
        best = details["selected"]
        if policy == "rolling_weekly":
            simulation[policy] = simulate(
                test, test_forecasts, panel.sales[:test_start], costs, policy,
                best["safety"], best["lot_scale"],
            )
            continue
        simulation[policy], traces[policy] = simulate(
            test, test_forecasts, panel.sales[:test_start], costs, policy,
            best["safety"], best["lot_scale"], export=True,
        )
    improvements = reductions(simulation["static"], simulation["dynamic"])
    score = test_scores[chosen]["30"]["high_volume"]["one_minus_mape_pct"]
    targets = [
        {"measure": "Forecast series", "target": 5000, "observed": n_skus},
        {"measure": "30-day 1−MAPE on high-volume series (%)", "target": 92, "observed": score},
        {"measure": "Holding cost reduction (%)", "target": 15, "observed": improvements["holding_cost"]},
        {"measure": "Stockout lost revenue reduction (%)", "target": 10,
         "observed": improvements["stockout_lost_revenue"]},
    ]
    for row in targets:
        row["met"] = row["observed"] is not None and row["observed"] >= row["target"]
    result = {
        "data": panel.label, "mode": args.mode, "seed": args.seed,
        "series": n_skus, "days": n_days, "training_days_at_final_fit": test_start,
        "training_dates": dates_for(panel, 0, test_start),
        "validation_dates": dates_for(panel, validation_start, test_start),
        "forecast_test_dates": dates_for(panel, test_start, test_start + 30),
        "simulation_test_dates": dates_for(panel, test_start, n_days),
        "weather_input": "past-only regional temperature climatology" if panel.weather is not None else None,
        "selection": {"model": chosen, "metric": "30-day high-volume MAPE, positive actuals",
                      "validation_scores": validation_metrics, "high_volume_series": len(high),
                      "high_volume_definition": "top 20% by mean sales over 90 days before validation",
                      "pilot_series": panel.ids[pilot].tolist()},
        "forecast_test": test_scores, "pilot_forecast_test": pilot_scores,
        "costs_assumed": True, "inventory_validation": tuning, "inventory_test": simulation,
        "inventory_reduction_pct": improvements, "targets": targets,
        "reduction_vs_rolling_weekly_pct": reductions(simulation["rolling_weekly"], simulation["dynamic"]),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pd.DataFrame(targets).to_csv(args.out / "targets.csv", index=False)
    n_forecast = 30
    frame = pd.DataFrame({
        "date": np.repeat(panel.dates[test_start:test_start + n_forecast], n_skus),
        "sku": np.tile(panel.ids, n_forecast), "actual_units": test[:n_forecast].ravel(),
        "forecast_units": test_predictions[chosen].ravel(),
        "high_volume": np.tile(np.isin(np.arange(n_skus), high), n_forecast),
    })
    frame.to_csv(args.out / "forecasts.csv.gz", index=False, float_format="%.4f")
    orders, arrivals, balance, unmet = traces["dynamic"]
    days, indices = np.nonzero(orders > 0)
    dates = panel.dates[test_start:n_days]
    pd.DataFrame({
        "sku": panel.ids[indices], "order_date": dates[days],
        "expected_arrival": panel.dates[test_start + days + costs.lead[indices]],
        "lead_time_days": costs.lead[indices], "order_qty": orders[days, indices].astype(int),
    }).to_csv(args.out / "reorder_plan.csv.gz", index=False)
    pd.DataFrame({
        "date": dates, "actual_demand_units": test.sum(axis=1),
        "incoming_units": arrivals.sum(axis=1), "on_hand_units": balance.sum(axis=1),
        "stockout_units": unmet.sum(axis=1), "ordered_units": orders.sum(axis=1),
    }).to_csv(args.out / "inventory_daily.csv", index=False)
    plots(args.out, panel, high, test_start, test, test_predictions[chosen], traces, result)
    print(pd.DataFrame(targets).to_string(index=False), flush=True)


if __name__ == "__main__":
    run(parse_args())
