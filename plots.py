"""Draw a forecast example and compare the three inventory policies."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_forecast(output, sku_id, dates, actual, forecast, stock, orders):
    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
    demand_chart, stock_chart = axes
    figure.suptitle(f"Demand forecast and reorder decisions · {sku_id}",
                    fontsize=16, fontweight="bold")

    demand_chart.plot(dates, actual, color="#252B3F", label="Actual demand")
    demand_chart.plot(dates, forecast, "--", color="#166E75", label="Forecast")
    demand_chart.set_ylabel("Units per day")
    demand_chart.legend(frameon=False, ncols=2)

    stock_chart.plot(dates, stock, color="#656CA5", label="End-of-day stock")
    order_days = orders > 0
    stock_chart.vlines(dates[order_days], 0, orders[order_days],
                       color="#DB673D", linewidth=3, label="Reorder quantity")
    stock_chart.set_ylabel("Units")
    stock_chart.legend(frameon=False, ncols=2)

    for chart in axes:
        chart.spines[["top", "right"]].set_visible(False)
        chart.grid(axis="y", alpha=0.18)

    figure.savefig(output / "forecast_and_reorders.png", dpi=155)
    plt.close(figure)


def plot_inventory_costs(output, inventory_results):
    figure, chart = plt.subplots(figsize=(10, 4.8), layout="constrained")
    cost_keys = ["holding_cost", "stockout_lost_revenue", "shipping_cost"]
    cost_labels = ["Holding", "Stockout lost revenue", "Shipping"]
    positions = np.arange(len(cost_labels))
    policies = [
        ("static", "Static weekly", "#A1A8BA"),
        ("rolling_weekly", "Rolling weekly", "#656CA5"),
        ("dynamic", "Forecast-driven", "#166E75"),
    ]

    for index, (policy, label, color) in enumerate(policies):
        offset = (index - 1) * 0.24
        values = []
        for key in cost_keys:
            values.append(inventory_results[policy][key] / 1000)
        chart.bar(positions + offset, values, width=0.22, label=label, color=color)

    chart.set_xticks(positions, cost_labels)
    chart.set_ylabel("Scenario dollars (thousands)")
    chart.set_title("Inventory costs over the 90-day holdout", loc="left", weight="bold")
    chart.spines[["top", "right"]].set_visible(False)
    chart.grid(axis="y", alpha=0.18)
    chart.set_axisbelow(True)
    chart.legend(frameon=False)
    figure.savefig(output / "inventory_costs.png", dpi=155)
    plt.close(figure)
