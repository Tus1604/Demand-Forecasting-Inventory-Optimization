"""Render the forecast, reorder triggers, and inventory cost comparison."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plots(out, panel, high, start, actual, predicted, traces, result):
    sku = high[len(high) // 2]
    dates = panel.dates[start:start + len(predicted)]
    orders, _, balance, _ = traces["dynamic"]
    colors = ["#166E75", "#DB673D", "#656CA5"]
    fig, (demand_ax, stock_ax) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                              layout="constrained")
    fig.suptitle(f"Demand forecast and reorder decisions · {panel.ids[sku]}", fontsize=16,
                 fontweight="bold")
    demand_ax.plot(dates, actual[:30, sku], color="#252B3F", label="Actual demand")
    demand_ax.plot(dates, predicted[:, sku], color=colors[0], linestyle="--", label="Forecast")
    demand_ax.set_ylabel("Units per day")
    demand_ax.legend(frameon=False, ncols=2)
    stock_ax.plot(dates, balance[:30, sku], color=colors[2], label="End-of-day stock")
    order_days = np.flatnonzero(orders[:30, sku])
    stock_ax.vlines(dates[order_days], 0, orders[order_days, sku], colors=colors[1],
                    linewidth=3, label="Reorder quantity")
    stock_ax.set_ylabel("Units")
    stock_ax.legend(frameon=False, ncols=2)
    for axis in (demand_ax, stock_ax):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.18)
    fig.savefig(out / "forecast_and_reorders.png", dpi=155)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 4.8), layout="constrained")
    keys = ["holding_cost", "stockout_lost_revenue", "shipping_cost"]
    labels = ["Holding", "Stockout lost revenue", "Shipping"]
    positions = np.arange(len(labels))
    for offset, policy, label, color in [(-0.24, "static", "Static weekly", "#A1A8BA"),
                                         (0.00, "rolling_weekly", "Rolling weekly", colors[2]),
                                         (0.24, "dynamic", "Forecast-driven", colors[0])]:
        values = [result["inventory_test"][policy][key] / 1000 for key in keys]
        axis.bar(positions + offset, values, width=.22, label=label, color=color)
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Scenario dollars (thousands)")
    axis.set_title("Inventory costs over the 90-day holdout", loc="left", weight="bold")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=.18)
    axis.set_axisbelow(True)
    axis.legend(frameon=False)
    fig.savefig(out / "inventory_costs.png", dpi=155)
    plt.close(fig)
