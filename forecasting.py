"""Build features, train forecasting models and measure their errors."""

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from statsmodels.tsa.arima.model import ARIMA

from data import calendar_features


def build_features(data, start, horizon):
    """Build rows for each forecast day and SKU using sales before start."""
    history = data.sales[:start]
    forecast_days = np.arange(start, start + horizon)
    num_skus = len(data.ids)

    # Normalize by recent sales so low- and high-volume SKUs can share a model.
    recent_sales = history[-56:]
    sales_scale = np.maximum(recent_sales.mean(axis=0), 0.4)
    sku_features = [np.log1p(sales_scale)]
    for window in (7, 14, 28, 112):
        sku_features.append(history[-window:].mean(axis=0) / sales_scale)
    sku_features.append(recent_sales.std(axis=0) / sales_scale)

    # A separate 0/1 column identifies each product segment and region.
    for category_ids in (data.segment, data.region):
        for category in range(int(category_ids.max()) + 1):
            sku_features.append(category_ids == category)
    sku_table = np.column_stack(sku_features)
    repeated_sku_table = np.repeat(sku_table[None, :, :], horizon, axis=0)

    # Align matching weekdays using eight weeks immediately before the forecast.
    sales_by_week = recent_sales.reshape(8, 7, num_skus)
    weekday_average = sales_by_week.mean(axis=0) / sales_scale
    forecast_steps = forecast_days - start
    matching_weekday = weekday_average[forecast_steps % 7]

    same_season_last_year = []
    for day in forecast_days:
        last_year_day = day - 364
        nearby_weeks = history[last_year_day - 14:last_year_day + 15:7]
        same_season_last_year.append(nearby_weeks.mean(axis=0))
    last_year_average = np.array(same_season_last_year) / sales_scale

    days_ahead = np.repeat((forecast_steps / 60)[:, None], num_skus, axis=1)
    calendar = calendar_features(data, forecast_days, start)

    # Feature array dimensions are forecast days, SKUs and feature columns.
    features = np.concatenate([
        calendar,
        repeated_sku_table,
        matching_weekday[:, :, None],
        last_year_average[:, :, None],
        days_ahead[:, :, None],
    ], axis=2)
    return sales_scale, features.astype(np.float32)


def training_rows(data, train_end, horizon, seed):
    random = np.random.default_rng(seed)
    feature_batches = []
    target_batches = []
    # Start once the year-ago feature has history. Stop before the validation or test dates.
    for start in range(406, train_end - horizon + 1, 21):
        scale, features = build_features(data, start, horizon)
        feature_rows = features.reshape(-1, features.shape[2])
        target_rows = (data.sales[start:start + horizon] / scale).ravel()
        sample_size = min(13_000, len(feature_rows))
        row_indices = random.choice(len(feature_rows), sample_size, replace=False)
        feature_batches.append(feature_rows[row_indices])
        target_batches.append(target_rows[row_indices])
    return np.concatenate(feature_batches), np.concatenate(target_batches)


def fit_models(data, train_end, horizon, mode, seed):
    features, targets = training_rows(data, train_end, horizon, seed)
    if mode == "full":
        from xgboost import XGBRegressor

        tree_name = "XGBoost"
        tree_model = XGBRegressor(
            n_estimators=210, max_depth=6, learning_rate=0.075,
            tree_method="hist", n_jobs=4, random_state=seed,
        )
    else:
        tree_name = "Histogram gradient boosting"
        tree_model = HistGradientBoostingRegressor(
            max_iter=125, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed,
        )

    ridge_model = Ridge(alpha=2.0)
    tree_model.fit(features, targets)
    ridge_model.fit(features, targets)
    return {tree_name: tree_model, "Pooled ridge": ridge_model}


def forecast(data, start, horizon, models):
    scale, features = build_features(data, start, horizon)
    feature_rows = features.reshape(-1, features.shape[2])

    # The baseline averages the past four sales values for each weekday.
    previous_weeks = data.sales[start - 28:start].reshape(4, 7, len(data.ids))
    weekday_average = previous_weeks.mean(axis=0)
    predictions = {"Weekly seasonal average": weekday_average[np.arange(horizon) % 7]}

    for name, model in models.items():
        predicted = model.predict(feature_rows)
        predicted = predicted.reshape(horizon, len(data.ids)) * scale
        predictions[name] = np.maximum(predicted, 0)
    return predictions


def arima_prediction(sales, known_weekdays, forecast_weekdays):
    model = ARIMA(sales, exog=known_weekdays, order=(2, 0, 1))
    fitted_model = model.fit(method_kwargs={"maxiter": 120})
    return fitted_model.forecast(len(forecast_weekdays), exog=forecast_weekdays)


def prophet_prediction(data, start, horizon, sales):
    from prophet import Prophet

    history_start = start - len(sales)
    training = pd.DataFrame({
        "ds": data.dates[history_start:start],
        "y": sales,
        "holiday": data.holiday[history_start:start],
    })
    future = pd.DataFrame({
        "ds": data.dates[start:start + horizon],
        "holiday": data.holiday[start:start + horizon],
    })
    model = Prophet(
        weekly_seasonality=True, yearly_seasonality=True,
        daily_seasonality=False, uncertainty_samples=0,
    )
    model.add_regressor("holiday")
    model.fit(training)
    return model.predict(future)["yhat"].to_numpy()


def pilot_forecast(data, start, horizon, sku_indices, mode):
    """Compare ARIMA and, in full mode, Prophet on a small SKU sample."""
    predictions = {"ARIMA(2,0,1)": []}
    if mode == "full":
        logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
        predictions["Prophet"] = []

    history_days = 730
    dates = data.dates[start - history_days:start + horizon]
    weekday_columns = pd.get_dummies(dates.dayofweek, drop_first=True, dtype=float).to_numpy()
    known_weekdays = weekday_columns[:history_days]
    forecast_weekdays = weekday_columns[history_days:]

    for sku in sku_indices:
        sales = data.sales[start - history_days:start, sku].astype(float)
        arima_values = arima_prediction(sales, known_weekdays, forecast_weekdays)
        predictions["ARIMA(2,0,1)"].append(arima_values)
        if mode == "full":
            prophet_values = prophet_prediction(data, start, horizon, sales)
            predictions["Prophet"].append(prophet_values)

    for name in predictions:
        predictions[name] = np.maximum(np.column_stack(predictions[name]), 0)
    return predictions


def metrics(actual, predicted):
    error = np.abs(actual - predicted)
    positive = actual > 0

    # Percentage error is undefined on a day with zero actual sales.
    mape = None
    forecast_score = None
    if positive.any():
        relative_error = error[positive] / actual[positive]
        average_error = float(relative_error.mean(dtype=np.float64))
        mape = 100 * average_error
        forecast_score = 100 * (1 - average_error)

    total_sales = float(actual.sum(dtype=np.float64))
    wape = None
    if total_sales > 0:
        wape = 100 * float(error.sum(dtype=np.float64)) / total_sales

    return {
        "mape_pct_positive_actuals": mape,
        "one_minus_mape_pct": forecast_score,
        "wape_pct": wape,
        "mae_units": float(error.mean(dtype=np.float64)),
        "zero_actual_pct": 100 * float((~positive).mean()),
    }
