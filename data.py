"""Load the sales history and the information available for each forecast date."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar


class SalesData:
    """Sales are stored in a table with one row per day and one column per SKU."""

    def __init__(self, sales, dates, ids, segment, region, holiday, weather, label):
        self.sales = sales
        self.dates = dates
        self.ids = ids
        self.segment = segment
        self.region = region
        self.holiday = holiday
        self.weather = weather
        self.label = label


def typical_temperature(data, future_dates, forecast_start):
    """Estimate temperatures from nearby days of the year in the known history."""
    past_days = data.dates[:forecast_start].dayofyear.to_numpy()
    future_days = future_dates.dayofyear.to_numpy()

    # Compare every forecast date with every known date. Wrap around New Year.
    distance = np.abs(future_days[:, None] - past_days[None, :])
    distance = np.minimum(distance, 366 - distance)
    nearby = (distance <= 7).astype(float)

    temperature_sum = np.dot(nearby, data.weather[:forecast_start])
    number_of_days = nearby.sum(axis=1)
    return temperature_sum / number_of_days[:, None]


def calendar_features(data, forecast_days, forecast_start):
    dates = data.dates[forecast_days]
    day_of_year = dates.dayofyear.to_numpy()
    weekday = dates.dayofweek.to_numpy()

    # Sine and cosine let the model see the start and end of a year as neighbors.
    angle = 2 * np.pi * (day_of_year - 1) / 365.25
    columns = [np.sin(angle), np.cos(angle), data.holiday[forecast_days]]
    for day in range(6):
        columns.append((weekday == day).astype(float))

    # Every SKU shares the same calendar. Temperatures depend on its region.
    one_calendar = np.column_stack(columns)
    calendar_by_sku = np.repeat(one_calendar[:, None, :], len(data.ids), axis=1)
    if data.weather is None:
        return calendar_by_sku

    regional_temperature = typical_temperature(data, dates, forecast_start)
    sku_temperature = regional_temperature[:, data.region] / 30
    return np.concatenate([calendar_by_sku, sku_temperature[:, :, None]], axis=2)


def synthetic(skus=5100, seed=42):
    """Generate daily unit sales with weekly, annual, holiday and weather effects."""
    random = np.random.default_rng(seed)
    num_days = 1160
    dates = pd.date_range("2022-01-01", periods=num_days + 60)
    holidays = USFederalHolidayCalendar().holidays(dates[0], dates[-1])
    is_holiday = dates.isin(holidays).astype(np.float32)

    segments = np.arange(skus) % 5
    regions = random.integers(0, 4, size=skus)
    typical_sales = np.clip(random.lognormal(3.8, 1.1, skus), 2, 550)

    angle = 2 * np.pi * (dates.dayofyear.to_numpy() - 1) / 365.25
    average_temp = np.array([16, 19, 10, 23])
    seasonal_temp_change = np.array([9, 14, 15, 7])
    normal_temp = average_temp - np.cos(angle - 0.35)[:, None] * seasonal_temp_change
    weather = normal_temp + random.normal(0, 1.8, normal_temp.shape)
    weather_sensitivity = np.array([0.20, -0.19, 0.10, -0.05, 0.08])
    weather_effect = (weather[:num_days, regions] - 17) / 20
    weather_effect *= weather_sensitivity[segments]

    # Rows are product segments, columns are weekdays from Monday through Sunday.
    weekly_pattern = np.array([
        [0.91, 0.93, 0.96, 0.98, 1.06, 1.16, 1.13],
        [1.12, 1.09, 1.01, 0.98, 0.95, 0.92, 0.93],
        [0.89, 0.93, 0.97, 0.98, 1.08, 1.31, 0.94],
        [1.00, 1.01, 1.02, 0.98, 0.93, 1.02, 1.04],
        [0.93, 0.94, 0.96, 0.99, 1.02, 1.11, 1.15],
    ])
    weekdays = dates[:num_days].dayofweek.to_numpy()
    weekly = weekly_pattern[segments[None, :], weekdays[:, None]]
    peak_season = np.array([0.6, 1.8, -0.8, 0.1, 2.6])
    season = np.sin(angle[:num_days, None] + peak_season[segments])
    holiday_uplift = np.array([0.24, 0.12, 0.29, -0.17, 0.18])
    holiday_effect = is_holiday[:num_days, None] * holiday_uplift[segments]

    trend_per_day = random.uniform(-0.00018, 0.00035, skus)
    trend = np.arange(num_days)[:, None] * trend_per_day
    noise = random.normal(0, 0.025, (num_days, skus))
    expected_sales = typical_sales * weekly * (
        1 + weather_effect + holiday_effect + 0.20 * season + trend + noise
    )
    sales = random.poisson(np.maximum(expected_sales, 0.1)).astype(np.float32)
    ids = np.array([f"SKU-{number:05d}" for number in range(1, skus + 1)])

    return SalesData(sales, dates, ids, segments, regions, is_holiday, weather,
                     f"generated retail scenario, seed {seed}")


def sample_m5_rows(sales_file, skus):
    # Process chunks so we do not need to load the entire wide CSV into memory.
    batches = []
    rows_kept = 0
    for chunk in pd.read_csv(sales_file, chunksize=250):
        if "id" not in chunk:
            # The Nixtla copy does not have Kaggle's submission ID column.
            chunk["id"] = chunk["item_id"].astype(str) + "_" + chunk["store_id"].astype(str)

        # A stable hash samples across the full file instead of taking the first SKUs.
        chunk["selection_key"] = pd.util.hash_pandas_object(chunk["id"], index=False)
        batch = chunk.nsmallest(skus, "selection_key")
        batches.append(batch)
        rows_kept += len(batch)
        if rows_kept >= skus * 2:
            batches = [pd.concat(batches).nsmallest(skus, "selection_key")]
            rows_kept = len(batches[0])

    return pd.concat(batches).nsmallest(skus, "selection_key")


def m5(archive, skus, weather_file=None):
    with ZipFile(archive) as bundle:
        members = {}
        for name in bundle.namelist():
            members[Path(name).name] = name

        if "sales_train_evaluation.csv" in members:
            sales_name = "sales_train_evaluation.csv"
        elif "sales_train_validation.csv" in members:
            sales_name = "sales_train_validation.csv"
        else:
            raise ValueError("The M5 ZIP must contain sales_train_evaluation.csv or sales_train_validation.csv")

        with bundle.open(members["calendar.csv"]) as file:
            calendar = pd.read_csv(file, parse_dates=["date"])
        with bundle.open(members[sales_name]) as file:
            sales = sample_m5_rows(file, skus)

    # M5 stores days in columns. Transpose to match the simulator's layout.
    sales_columns = sales.filter(regex=r"^d_\d+$")
    demand = sales_columns.to_numpy(dtype=np.float32).T
    dates = pd.DatetimeIndex(calendar["date"])
    is_holiday = calendar["event_type_1"].isin(["National", "Religious"]).to_numpy()
    regions, states = pd.factorize(sales["state_id"], sort=True)
    segments, _ = pd.factorize(sales["dept_id"], sort=True)

    weather = None
    if weather_file:
        observations = pd.read_csv(weather_file, parse_dates=["date"])
        by_state = observations.pivot(index="date", columns="region", values="temperature_c")
        weather = by_state.reindex(index=dates, columns=states).to_numpy()
        if not np.isfinite(weather[:len(demand)]).all():
            raise ValueError("Weather CSV needs a finite reading for every sales date and selected state")

    return SalesData(demand, dates, sales["id"].to_numpy(), segments, regions, is_holiday,
                     weather, f"M5 observed retail unit sales, {sales_name}, item-store series")


def load_data(args):
    if args.m5_zip:
        return m5(args.m5_zip, args.skus, args.weather_csv)
    if args.weather_csv:
        raise ValueError("--weather-csv is for --m5-zip. The generated data includes its own weather.")
    return synthetic(args.skus, args.seed)
