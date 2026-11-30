"""Simulate daily inventory, compare reorder rules and calculate their costs."""

import numpy as np


POLICIES = ("static", "rolling_weekly", "dynamic")


def cost_scenario(num_skus, seed):
    """Create one set of cost and lead-time assumptions for all three policies."""
    random = np.random.default_rng(seed + 1000)
    sell_price = random.uniform(4, 32, num_skus)
    lead_days = random.integers(3, 9, num_skus)
    annual_holding_rate = random.uniform(0.17, 0.30, num_skus)
    fixed_shipping = random.uniform(2, 12, num_skus)
    shipping_per_unit = random.uniform(0.04, 0.18, num_skus)
    return {
        "sell_price": sell_price,
        "lead_days": lead_days,
        "daily_holding": sell_price * annual_holding_rate / 365,
        "fixed_shipping": fixed_shipping,
        "shipping_per_unit": shipping_per_unit,
    }


def simulate(actual, forecasts, history, costs, policy, safety, lot_scale=1.0, export=False):
    """Replay demand in date order. Arrays let us handle all SKUs each day."""
    num_days, num_skus = actual.shape
    sku_columns = np.arange(num_skus)
    recent_sales = history[-56:]
    average_sales = recent_sales.mean(axis=0)
    weeks = recent_sales.reshape(8, 7, num_skus)
    daily_difference = weeks - weeks.mean(axis=0)
    demand_variation = np.sqrt(np.mean(daily_difference ** 2, axis=(0, 1)))

    lead_days = costs["lead_days"]
    last_receipt_day = num_days + int(lead_days.max())
    scheduled_receipts = np.zeros((last_receipt_day + 1, num_skus))
    starting_stock = np.ceil(average_sales * 8)
    on_hand = starting_stock.copy()
    on_order = np.zeros(num_skus)

    if policy == "dynamic":
        # Economic order quantity balances the fixed fee per order with holding cost.
        economic_quantity = np.sqrt(
            2 * costs["fixed_shipping"] * average_sales / costs["daily_holding"]
        )
        extra_days = lot_scale * economic_quantity / np.maximum(average_sales, 0.1)
        order_coverage = np.clip(np.rint(extra_days), 2, 10).astype(int)
    elif policy == "rolling_weekly":
        # The loop only reads slices that end before today's actual demand.
        sales_timeline = np.concatenate([recent_sales, actual])

    holding_cost = 0.0
    stockout_loss = 0.0
    shipping_cost = 0.0
    lost_units = 0.0
    ordered_units = 0.0
    purchase_orders = 0
    if export:
        daily_orders = np.zeros(actual.shape)
        daily_balance = np.zeros(actual.shape)
        daily_lost = np.zeros(actual.shape)

    for day in range(num_days):
        # Start the day by receiving earlier orders.
        arrived = scheduled_receipts[day]
        on_hand += arrived
        on_order -= arrived
        stock_position = on_hand + on_order

        if policy == "dynamic":
            # Forecasts contain the next 18 days as known at the latest forecast date.
            demand_by_day = forecasts[day].cumsum(axis=0)
            trigger_days = lead_days + 1
            target_days = lead_days + order_coverage
            trigger_demand = demand_by_day[trigger_days - 1, sku_columns]
            target_demand = demand_by_day[target_days - 1, sku_columns]
            reorder_point = trigger_demand + safety * demand_variation * np.sqrt(trigger_days)
            target_stock = target_demand + safety * demand_variation * np.sqrt(target_days)
            should_order = stock_position <= reorder_point
        else:
            # Every SKU has one review day per week.
            target_days = lead_days + 7
            daily_estimate = average_sales
            if policy == "rolling_weekly":
                daily_estimate = sales_timeline[day:day + 56].mean(axis=0)
            target_stock = daily_estimate * target_days
            target_stock = target_stock + safety * demand_variation * np.sqrt(target_days)
            should_order = day % 7 == sku_columns % 7

        order_qty = np.maximum(np.ceil(target_stock) - stock_position, 0)
        order_qty = np.where(should_order, order_qty, 0)
        delivery_day = day + lead_days
        scheduled_receipts[delivery_day, sku_columns] += order_qty
        on_order += order_qty

        # Fulfill today's sales from available stock. Shortages count as lost sales.
        shipped = np.minimum(on_hand, actual[day])
        unmet = actual[day] - shipped
        on_hand -= shipped

        holding_cost += np.dot(on_hand, costs["daily_holding"])
        stockout_loss += np.dot(unmet, costs["sell_price"])
        orders_placed = order_qty > 0
        shipping_cost += (
            np.dot(orders_placed, costs["fixed_shipping"])
            + np.dot(order_qty, costs["shipping_per_unit"])
        )
        lost_units += float(unmet.sum())
        ordered_units += order_qty.sum()
        purchase_orders += orders_placed.sum()

        if export:
            daily_orders[day] = order_qty
            daily_balance[day] = on_hand
            daily_lost[day] = unmet

    fill_rate = None
    total_demand = float(actual.sum())
    if total_demand > 0:
        fill_rate = float(100 * (1 - lost_units / total_demand))

    results = {
        "holding_cost": float(holding_cost),
        "stockout_lost_revenue": float(stockout_loss),
        "shipping_cost": float(shipping_cost),
        "lost_units": float(lost_units),
        "ordered_units": float(ordered_units),
        "purchase_orders": int(purchase_orders),
        "total_modeled_cost": float(holding_cost + stockout_loss + shipping_cost),
        "fill_rate_pct": fill_rate,
        "closing_on_hand_units": float(on_hand.sum()),
        "closing_in_transit_units": float(on_order.sum()),
    }
    if not export:
        return results

    daily_receipts = scheduled_receipts[:num_days]
    # Account for every unit of stock and every order at the end of the replay.
    received = daily_receipts.sum(axis=0)
    fulfilled = (actual - daily_lost).sum(axis=0)
    assert np.allclose(starting_stock + received, daily_balance[-1] + fulfilled)
    assert np.allclose(daily_orders.sum(axis=0), received + on_order)
    return results, {
        "orders": daily_orders,
        "receipts": daily_receipts,
        "balance": daily_balance,
        "lost": daily_lost,
    }


def tune_policy(actual, forecasts, history, costs, policy):
    """Pick the settings with the lowest cost on the validation period."""
    safety_values = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)
    lot_scales = (1.0,)
    if policy == "dynamic":
        lot_scales = (0.60, 0.85, 1.0, 1.25)

    evaluated = []
    best = None
    for safety in safety_values:
        for lot_scale in lot_scales:
            result = simulate(actual, forecasts, history, costs, policy, safety, lot_scale)
            result["safety"] = safety
            result["lot_scale"] = lot_scale
            evaluated.append(result)
            if best is None or result["total_modeled_cost"] < best["total_modeled_cost"]:
                best = result
    return best, evaluated


def reductions(baseline, forecast_driven):
    keys = ("holding_cost", "stockout_lost_revenue", "shipping_cost", "total_modeled_cost")
    savings = {}
    for key in keys:
        savings[key] = None
        if baseline[key] > 0:
            savings[key] = 100 * (1 - forecast_driven[key] / baseline[key])
    return savings
