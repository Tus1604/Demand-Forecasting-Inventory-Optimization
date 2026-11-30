"""Generate a reproducible scenario or read the M5 public retail panel."""

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar


@dataclass
class Panel:
    sales: np.ndarray
    dates: pd.DatetimeIndex
    ids: np.ndarray
    segment: np.ndarray
    region: np.ndarray
    holiday: np.ndarray
    weather: np.ndarray | None
    label: str

    def calendar(self, days, cut):
        dates = self.dates[days]
        year_phase = 2 * np.pi * (dates.dayofyear.to_numpy() - 1) / 365.25
        dow = dates.dayofweek.to_numpy()
        features = [np.sin(year_phase), np.cos(year_phase), self.holiday[days]]
        features.extend((dow == day).astype(float) for day in range(6))
        result = np.broadcast_to(
            np.column_stack(features)[:, None, :],
            (len(days), len(self.ids), len(features)),
        )
        if self.weather is None:
            return result

        # Estimate normal temperatures using observations before the forecast origin.
        historical_doy = self.dates[:cut].dayofyear.to_numpy()
        target_doy = dates.dayofyear.to_numpy()
        distance = np.abs(target_doy[:, None] - historical_doy[None, :])
        same_season = (np.minimum(distance, 366 - distance) <= 7).astype(float)
        normal_temperature = (same_season @ self.weather[:cut]) / same_season.sum(axis=1)[:, None]
        temperature = normal_temperature[:, self.region]
        return np.concatenate((result, temperature[:, :, None] / 30), axis=2)


def synthetic(skus=5100, seed=42):
    rng = np.random.default_rng(seed)
    n_days = 1160
    dates = pd.date_range("2022-01-01", periods=n_days + 60)
    dated_holidays = USFederalHolidayCalendar().holidays(dates[0], dates[-1])
    holiday = dates.isin(dated_holidays).astype(np.float32)
    segment = np.arange(skus) % 5
    region = rng.integers(0, 4, size=skus)
    base = np.clip(rng.lognormal(3.8, 1.1, skus), 2, 550)
    market_day = np.arange(n_days)[:, None]
    annual = 2 * np.pi * (dates.dayofyear.to_numpy() - 1) / 365.25
    temp_normal = (
        np.array([16, 19, 10, 23])[None, :]
        - np.cos(annual - 0.35)[:, None] * [9, 14, 15, 7]
    )
    weather = temp_normal + rng.normal(0, 1.8, temp_normal.shape)
    weather_effect = ((weather[:n_days, region] - 17) / 20) * np.array(
        [0.20, -0.19, 0.10, -0.05, 0.08]
    )[segment]
    weekly_pattern = np.array([
        [0.91, 0.93, 0.96, 0.98, 1.06, 1.16, 1.13],
        [1.12, 1.09, 1.01, 0.98, 0.95, 0.92, 0.93],
        [0.89, 0.93, 0.97, 0.98, 1.08, 1.31, 0.94],
        [1.00, 1.01, 1.02, 0.98, 0.93, 1.02, 1.04],
        [0.93, 0.94, 0.96, 0.99, 1.02, 1.11, 1.15],
    ])
    weekday = dates[:n_days].dayofweek.to_numpy()
    weekly = weekly_pattern[segment[None, :], weekday[:, None]]
    season = np.sin(annual[:n_days, None] + np.array([0.6, 1.8, -0.8, 0.1, 2.6])[segment])
    holiday_effect = holiday[:n_days, None] * np.array([0.24, 0.12, 0.29, -0.17, 0.18])[segment]
    trend = rng.uniform(-0.00018, 0.00035, skus) * market_day
    noise = rng.normal(0, 0.025, (n_days, skus))
    level = base * weekly * (1 + weather_effect + holiday_effect + 0.20 * season + trend + noise)
    demand = rng.poisson(np.maximum(level, 0.1)).astype(np.float32)
    ids = np.array([f"SKU-{i + 1:05d}" for i in range(skus)])
    return Panel(demand, dates, ids, segment, region, holiday, weather,
                 f"generated retail scenario, seed {seed}")


def m5(archive: Path, skus: int, weather_file: Path | None = None):
    with ZipFile(archive) as bundle:
        members = {Path(name).name: name for name in bundle.namelist()}
        if "sales_train_evaluation.csv" not in members and "sales_train_validation.csv" not in members:
            raise ValueError("The M5 ZIP must contain sales_train_evaluation.csv or sales_train_validation.csv")
        sales_file = next(name for name in ("sales_train_evaluation.csv", "sales_train_validation.csv")
                          if name in members)
        with bundle.open(members["calendar.csv"]) as handle:
            calendar = pd.read_csv(handle, parse_dates=["date"])
        with bundle.open(members[sales_file]) as handle:
            selected = []
            for chunk in pd.read_csv(handle, chunksize=250):
                # Keep all stores represented and select a fixed panel by identity.
                # The Nixtla mirror omits the Kaggle submission identifier.
                if "id" not in chunk:
                    chunk["id"] = chunk["item_id"].astype(str) + "_" + chunk["store_id"].astype(str)
                chunk["_selection_key"] = pd.util.hash_pandas_object(chunk["id"], index=False)
                selected.append(chunk.nsmallest(min(skus, len(chunk)), "_selection_key"))
                if sum(len(frame) for frame in selected) >= skus * 2:
                    selected = [pd.concat(selected).nsmallest(skus, "_selection_key")]
            sales = pd.concat(selected).nsmallest(skus, "_selection_key")
    demand = sales.filter(regex=r"^d_\d+$").to_numpy(dtype=np.float32).T
    dates = pd.DatetimeIndex(calendar["date"])
    holiday = calendar["event_type_1"].isin(["National", "Religious"]).to_numpy()
    region, states = pd.factorize(sales["state_id"], sort=True)
    weather = None
    if weather_file:
        observations = pd.read_csv(weather_file, parse_dates=["date"])
        weather = observations.pivot(index="date", columns="region", values="temperature_c")
        weather = weather.reindex(index=dates, columns=states).to_numpy()
        if not np.isfinite(weather[:len(demand)]).all():
            raise ValueError("Weather CSV needs a finite reading for every sales date and selected state")
    segment = pd.factorize(sales["dept_id"], sort=True)[0]
    return Panel(demand, dates, sales["id"].to_numpy(), segment, region, holiday, weather,
                 f"M5 observed retail unit sales, {sales_file}, item-store series")


def load_panel(args):
    if args.m5_zip:
        return m5(args.m5_zip, args.skus, args.weather_csv)
    if args.weather_csv:
        raise ValueError("--weather-csv is for --m5-zip. The generated panel includes its own weather.")
    return synthetic(args.skus, args.seed)
