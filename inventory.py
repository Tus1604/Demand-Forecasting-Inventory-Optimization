"""Compare replenishment policies with a daily lost-sales inventory simulator."""

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass
class Costs:
    lead: np.ndarray
    holding: np.ndarray
    freight_fixed: np.ndarray
    freight_unit: np.ndarray
    sell_price: np.ndarray


def cost_scenario(n_skus, seed):
    rng = np.random.default_rng(seed + 1000)
    price = rng.uniform(4, 32, n_skus)
    return Costs(rng.integers(3, 9, n_skus),
                 price * rng.uniform(0.17, 0.30, n_skus) / 365,
                 rng.uniform(2, 12, n_skus),
                 rng.uniform(0.04, 0.18, n_skus), price)


def simulate(actual, forecasts, history, costs, policy, safety, lot_scale=1.0, export=False):
    # Forecast rows contain the next 18 daily predictions as known on each simulation day.
    n_days, n_skus = actual.shape
    sku = np.arange(n_skus)
    mean = history[-56:].mean(axis=0)
    weeks = history[-56:].reshape(8, 7, n_skus)
    weekday_average = weeks.mean(axis=0)
    error_scale = np.sqrt(np.mean((weeks - weekday_average) ** 2, axis=(0, 1)))
    opening = np.ceil(mean * 8)
    on_hand = opening.copy()
    in_transit = np.zeros(n_skus)
    receipts = np.zeros((n_days + int(costs.lead.max()) + 1, n_skus))
    eoq = np.sqrt(2 * costs.freight_fixed * mean / costs.holding)
    coverage = np.clip(np.rint(lot_scale * eoq / np.maximum(mean, 0.1)), 2, 10).astype(int)
    totals = np.zeros(6)
    trace = []
    for day in range(n_days):
        arriving = receipts[day]
        on_hand += arriving
        in_transit -= arriving
        position = on_hand + in_transit
        if policy == "static" or policy == "rolling_weekly":
            protection = costs.lead + 7
            recent_mean = mean
            if policy == "rolling_weekly":
                known_demand = (
                    np.concatenate((history[-(56 - day):], actual[:day]))
                    if day < 56 else actual[day - 56:day]
                )
                recent_mean = known_demand.mean(axis=0)
            target = np.ceil(recent_mean * protection + safety * error_scale * np.sqrt(protection))
            check_today = day % 7 == sku % 7
        else:
            cumulative = np.vstack((np.zeros(n_skus), forecasts[day].cumsum(axis=0)))
            trigger = cumulative[costs.lead + 1, sku] + safety * error_scale * np.sqrt(costs.lead + 1)
            protection = costs.lead + coverage
            target = np.ceil(cumulative[protection, sku] + safety * error_scale * np.sqrt(protection))
            check_today = position <= trigger
        qty = np.where(check_today, np.maximum(target - position, 0), 0)
        receipts[day + costs.lead, sku] += qty
        in_transit += qty
        fulfilled = np.minimum(on_hand, actual[day])
        lost = actual[day] - fulfilled
        on_hand -= fulfilled
        holding = on_hand @ costs.holding
        lost_revenue = lost @ costs.sell_price
        freight = (qty > 0) @ costs.freight_fixed + qty @ costs.freight_unit
        totals += [holding, lost_revenue, freight, lost.sum(), qty.sum(), (qty > 0).sum()]
        if export:
            trace.append(np.stack([qty, arriving, on_hand, lost]))
    results = dict(zip(("holding_cost", "stockout_lost_revenue", "shipping_cost",
                        "lost_units", "ordered_units", "purchase_orders"), totals.tolist()))
    results["total_modeled_cost"] = float(sum(totals[:3]))
    results["fill_rate_pct"] = float(100 * (1 - totals[3] / actual.sum())) if actual.sum() else None
    results["closing_on_hand_units"] = float(on_hand.sum())
    results["closing_in_transit_units"] = float(in_transit.sum())
    if export:
        orders, arrival, balance, unmet = np.stack(trace, axis=1)
        assert np.allclose(opening + arrival.sum(axis=0), balance[-1] + (actual - unmet).sum(axis=0))
        assert np.allclose(orders.sum(axis=0), arrival.sum(axis=0) + in_transit)
        return results, (orders, arrival, balance, unmet)
    return results


def tune_policy(actual, forecasts, history, costs, policy):
    candidates = tuple(product((0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0),
                               (0.60, 0.85, 1.0, 1.25) if policy == "dynamic" else (1.0,)))
    evaluated = []
    for safety, lot_scale in candidates:
        results = simulate(actual, forecasts, history, costs, policy, safety, lot_scale)
        evaluated.append({"safety": safety, "lot_scale": lot_scale, **results})
    return min(evaluated, key=lambda row: row["total_modeled_cost"]), evaluated


def reductions(static, dynamic):
    keys = ("holding_cost", "stockout_lost_revenue", "shipping_cost", "total_modeled_cost")
    return {key: (100 * (1 - dynamic[key] / static[key]) if static[key] else None)
            for key in keys}
