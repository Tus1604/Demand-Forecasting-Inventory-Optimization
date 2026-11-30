"""Save the results as JSON, CSV and charts."""

import json

import numpy as np
import pandas as pd

from plots import plot_forecast, plot_inventory_costs


def target_checks(num_skus, forecast_score, savings):
    comparisons = [
        ("Forecast series", 5000, num_skus),
        ("30-day 1−MAPE on high-volume series (%)", 92, forecast_score),
        ("Holding cost reduction (%)", 15, savings["holding_cost"]),
        ("Stockout lost revenue reduction (%)", 10, savings["stockout_lost_revenue"]),
    ]
    checks = []
    for measure, target, observed in comparisons:
        checks.append({
            "measure": measure,
            "target": target,
            "observed": observed,
            "met": observed is not None and observed >= target,
        })
    return checks


def save_results(output, data, test_start, high_volume, prediction, lead_days, inventory, report):
    output.mkdir(parents=True, exist_ok=True)
    report_json = json.dumps(report, indent=2, allow_nan=False)
    (output / "metrics.json").write_text(report_json + "\n", encoding="utf-8")
    target_table = pd.DataFrame(report["targets"])
    target_table.to_csv(output / "targets.csv", index=False)
    print(target_table.to_string(index=False), flush=True)

    num_skus = len(data.ids)
    forecast_days = len(prediction)
    test_sales = data.sales[test_start:]
    forecast_dates = data.dates[test_start:test_start + forecast_days]
    is_high_volume = np.zeros(num_skus, dtype=bool)
    is_high_volume[high_volume] = True

    # Flatten each day-by-SKU table in the same order to make one CSV row per pair.
    forecast_table = pd.DataFrame({
        "date": np.repeat(forecast_dates, num_skus),
        "sku": np.tile(data.ids, forecast_days),
        "actual_units": test_sales[:forecast_days].ravel(),
        "forecast_units": prediction.ravel(),
        "high_volume": np.tile(is_high_volume, forecast_days),
    })
    forecast_table.to_csv(output / "forecasts.csv.gz", index=False, float_format="%.4f")

    orders = inventory["orders"]
    order_days, sku_columns = np.nonzero(orders > 0)
    test_dates = data.dates[test_start:test_start + len(test_sales)]
    order_lead_times = lead_days[sku_columns]
    reorder_plan = pd.DataFrame({
        "sku": data.ids[sku_columns],
        "order_date": test_dates[order_days],
        "expected_arrival": data.dates[test_start + order_days + order_lead_times],
        "lead_time_days": order_lead_times,
        "order_qty": orders[order_days, sku_columns].astype(int),
    })
    reorder_plan.to_csv(output / "reorder_plan.csv.gz", index=False)

    daily_summary = pd.DataFrame({
        "date": test_dates,
        "actual_demand_units": test_sales.sum(axis=1),
        "incoming_units": inventory["receipts"].sum(axis=1),
        "on_hand_units": inventory["balance"].sum(axis=1),
        "stockout_units": inventory["lost"].sum(axis=1),
        "ordered_units": orders.sum(axis=1),
    })
    daily_summary.to_csv(output / "inventory_daily.csv", index=False)

    example = high_volume[len(high_volume) // 2]
    plot_forecast(
        output, data.ids[example], forecast_dates, test_sales[:forecast_days, example],
        prediction[:, example], inventory["balance"][:forecast_days, example],
        orders[:forecast_days, example],
    )
    plot_inventory_costs(output, report["inventory_test"])
