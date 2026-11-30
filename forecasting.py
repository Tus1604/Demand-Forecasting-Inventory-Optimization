"""Fixed-origin forecasting with causal features and chronological model comparison."""

import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA


def history_features(sales, cut):
    prior = sales[:cut]
    scale = np.maximum(prior[-56:].mean(axis=0), 0.4)
    means = [prior[-n:].mean(axis=0) / scale for n in (7, 14, 28, 112)]
    std = prior[-56:].std(axis=0) / scale
    weekday_level = prior[-56:].reshape(8, 7, -1).mean(axis=0) / scale
    trailing_means = np.column_stack([np.log1p(scale), *means, std])
    return scale, weekday_level, trailing_means


def feature_block(panel, cut, horizon):
    scale, weekday_level, trailing = history_features(panel.sales, cut)
    days = np.arange(cut, cut + horizon)
    steps = (days - cut)[:, None]
    calendar = panel.calendar(days, cut)
    year_ago = np.stack([panel.sales[day - 364 - 14:day - 364 + 15:7].mean(axis=0)
                          for day in days]) / scale
    weekday = weekday_level[(days - cut) % 7]
    static = np.column_stack([trailing, np.eye(panel.segment.max() + 1)[panel.segment],
                              np.eye(panel.region.max() + 1)[panel.region]])
    return scale, np.concatenate((
        calendar,
        np.broadcast_to(static, (horizon, *static.shape)),
        weekday[:, :, None],
        year_ago[:, :, None],
        np.broadcast_to(steps[:, :, None] / 60, (horizon, len(scale), 1)),
    ), axis=2).astype(np.float32)


def training_rows(panel, until, horizon, seed):
    rng = np.random.default_rng(seed)
    blocks, targets = [], []
    for cut in range(406, until - horizon + 1, 21):
        scale, block = feature_block(panel, cut, horizon)
        count = min(13_000, block.shape[0] * block.shape[1])
        rows = rng.choice(block.shape[0] * block.shape[1], count, replace=False)
        blocks.append(block.reshape(-1, block.shape[-1])[rows])
        targets.append((panel.sales[cut:cut + horizon] / scale).ravel()[rows])
    return np.concatenate(blocks), np.concatenate(targets)


def fit_models(panel, until, horizon, mode, seed):
    X, y = training_rows(panel, until, horizon, seed)
    if mode == "offline":
        trees = HistGradientBoostingRegressor(max_iter=125, max_leaf_nodes=31,
                                              l2_regularization=1.0, random_state=seed)
        tree_name = "Histogram gradient boosting"
    else:
        from xgboost import XGBRegressor
        trees = XGBRegressor(n_estimators=210, max_depth=6, learning_rate=0.075,
                             tree_method="hist", n_jobs=4, random_state=seed)
        tree_name = "XGBoost"
    models = {tree_name: trees.fit(X, y), "Pooled ridge": Ridge(alpha=2.0).fit(X, y)}
    return models


def forecast(panel, cut, horizon, models):
    scale, block = feature_block(panel, cut, horizon)
    X = block.reshape(-1, block.shape[-1])
    prediction = {"Weekly seasonal average": np.tile(
        panel.sales[cut - 28:cut].reshape(4, 7, -1).mean(axis=0),
        (int(np.ceil(horizon / 7)), 1),
    )[:horizon]}
    for name, model in models.items():
        prediction[name] = np.maximum(model.predict(X).reshape(horizon, -1) * scale, 0)
    return prediction


def pilot_forecast(panel, cut, horizon, sku_indices, mode):
    predictions = {"ARIMA(2,0,1)": []}
    if mode == "full":
        from prophet import Prophet
        logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
        predictions["Prophet"] = []
    fit_dates = panel.dates[cut - 730:cut]
    future_dates = panel.dates[cut:cut + horizon]
    for sku in sku_indices:
        sales = panel.sales[cut - 730:cut, sku].astype(float)
        weekday = pd.get_dummies(pd.DatetimeIndex(fit_dates.append(future_dates)).dayofweek,
                                 drop_first=True, dtype=float).to_numpy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model = ARIMA(sales, exog=weekday[:len(sales)], order=(2, 0, 1)).fit(
                method_kwargs={"maxiter": 120}
            )
        if any(isinstance(item.message, ConvergenceWarning) for item in caught):
            logging.getLogger(__name__).warning("ARIMA convergence warning for %s", panel.ids[sku])
        predictions["ARIMA(2,0,1)"].append(
            model.forecast(horizon, exog=weekday[len(sales):]))
        if mode == "full":
            model = Prophet(weekly_seasonality=True, yearly_seasonality=True,
                            daily_seasonality=False, uncertainty_samples=0)
            model.add_regressor("holiday")
            model.fit(pd.DataFrame({"ds": fit_dates, "y": sales,
                                    "holiday": panel.holiday[cut - 730:cut]}))
            future = pd.DataFrame({"ds": future_dates, "holiday": panel.holiday[cut:cut + horizon]})
            predictions["Prophet"].append(model.predict(future)["yhat"].to_numpy())
    return {name: np.maximum(np.column_stack(columns), 0) for name, columns in predictions.items()}


def metrics(actual, predicted):
    error = np.abs(actual - predicted)
    positive = actual > 0
    total = float(actual.sum(dtype=np.float64))
    mape = float((error[positive] / actual[positive]).mean(dtype=np.float64)) if positive.any() else None
    return {
        "mape_pct_positive_actuals": None if mape is None else 100 * mape,
        "one_minus_mape_pct": None if mape is None else 100 * (1 - mape),
        "wape_pct": 100 * float(error.sum(dtype=np.float64)) / total if total else None,
        "mae_units": float(error.mean(dtype=np.float64)),
        "zero_actual_pct": 100 * float((~positive).mean()),
    }
