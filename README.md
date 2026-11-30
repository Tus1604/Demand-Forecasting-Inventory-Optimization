# Demand Forecasting & Inventory Optimization

A Python project that forecasts daily demand across 5,100 SKUs and tests how forecast-driven replenishment changes inventory costs. It includes a reproducible synthetic scenario, a backtest on the public M5 retail dataset, and a lead-time-aware reorder simulator.

## Run it

Use Python 3.11–3.13. From this folder, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. For a quicker end-to-end check, run `python run.py --skus 100 --out outputs-smoke`. The included results were generated with Python 3.13, NumPy 2.3.5, pandas 2.3.3, scikit-learn 1.7.2 and statsmodels 0.14.5.

### XGBoost and Prophet

```bash
python -m pip install -r requirements-full.txt
python run.py --mode full --out outputs-full
```

Full mode uses XGBoost as the pooled tree candidate and adds Prophet to the 12-SKU comparison where ARIMA, the pooled models and the seasonal benchmark are scored on the same dates and SKUs. The global models each forecast the complete panel. The included benchmark ran scikit-learn histogram gradient boosting, pooled ridge, the seasonal benchmark and statsmodels ARIMA. The XGBoost and Prophet paths require additional packages and were not run for the included results. On macOS, XGBoost may require OpenMP. See the [XGBoost installation guide](https://xgboost.readthedocs.io/en/stable/install.html).

### Observed retail data

Download the [M5 competition data ZIP](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data), or the [archive used by Nixtla's dataset loader](https://github.com/Nixtla/m5-forecasts/blob/main/datasets/m5.zip), and pass its local path:

```bash
python run.py --m5-zip /path/to/m5.zip --out outputs-m5
```

The adapter selects item–store series by a stable hash of their IDs. An item sold in multiple stores gives multiple series. M5 uses event dates from its calendar. Optional `--weather-csv` accepts `date,region,temperature_c` with daily temperatures for every selected state and sales date. The ZIP adapter was checked with a fixture. The included 5,100-SKU scores use generated sales and temperature data.

## Results

The [GitHub Actions benchmark](../../actions) runs both datasets with XGBoost, Prophet and ARIMA. Each completed run lists the measurements and links to its forecast and reorder files. The local synthetic reference below uses histogram gradient boosting.

Seed 42. The forecast test ran from December 6, 2024 to January 4, 2025. The inventory simulation used the final 90 days of generated demand, from December 6, 2024 to March 5, 2025.

| Measure | Screenshot target | Measured |
|---|---:|---:|
| Unique SKUs forecast | 5,000+ | 5,100 |
| 30-day high-volume score (100% − MAPE) | ≥92% | 93.58% (6.42% MAPE) |
| Holding cost reduction vs. fixed weekly baseline | ≥15% | 55.66% |
| Stockout lost revenue reduction vs. fixed weekly baseline | ≥10% | 97.15% |

Histogram gradient boosting achieved **6.31% 14-day MAPE** and **6.42% 30-day MAPE** on the 1,020 high-volume SKUs. Across all 5,100 SKUs, 30-day MAPE was **15.49%** and WAPE was **8.11%**.

| Policy | Holding cost | Stockout lost revenue | Shipping cost | Unit fill rate |
|---|---:|---:|---:|---:|
| Fixed weekly | $2.51M | $17.34M | $5.17M | 97.73% |
| Rolling weekly | $2.69M | $12.52M | $5.24M | 98.38% |
| Forecast-driven | $1.11M | $0.49M | $5.41M | 99.93% |

The forecast-driven policy cut holding cost by **58.57%** and stockout lost revenue by **96.06%** versus the rolling weekly baseline. It spent **4.64% more on shipping** than the fixed weekly baseline. The large relative reduction in stockout losses corresponds to a roughly **2.2 percentage-point** fill rate improvement versus the fixed weekly baseline. Weekly policies used the upper safety setting in the tested grid, so these savings apply to the documented policies and assumptions.

A second full-panel run with `--seed 43` gave **93.45%** on the 30-day high-volume score, **55.14%** lower holding cost and **96.98%** lower stockout lost revenue versus the fixed weekly policy. Re-run with `python run.py --seed 43 --out outputs-seed43`.

## How the pipeline works

1. **Create the input panel.** Generate 1,160 days of demand with product segments, four regional temperature series, known holiday dates, different weekly patterns and demand noise. The final model training history spans 1,070 days.
2. **Build features at each forecast origin.** Use recent SKU-level demand averages, variability, weekday averages, seasonality from the previous year, product segment, regional temperature climatology and holiday flags. Compute climate estimates using temperatures observed before each forecast date. Train on sampled SKU-date rows across historical origins. Forecast the next 14 and 30 days directly from that history.
3. **Choose the pooled model on validation.** The high-volume cohort is the top 20% of SKUs by average sales in the 90 days before validation. Freeze this cohort, select a model on a 30-day portion of the 60-day validation window and refit using all history before the held-out test. Score the first 14 and 30 days of the test from a single origin. Daily MAPE averages percentage errors over SKU-days with positive actual demand. WAPE includes absolute errors on zero-demand days.
4. **Choose inventory policy settings on validation.** The static baseline checks inventory weekly and orders up to a target based on the 56-day average frozen at the start of the simulation. A second weekly baseline updates that average using previously realized demand. The forecast-driven policy reviews daily, uses forecast demand through the supplier lead time to set the trigger and uses economic order quantity to choose a target stock level. It refreshes its forecast every 30 days. Grid search picks the safety buffer for each policy and the lot size multiplier for the forecast-driven policy, using the sum of modeled costs. A fixed freight fee per order encourages batching. The amount paid for shipping also includes a unit fee.
5. **Replay 90 held-out days.** The policies share the same initial stock, demand and cost assumptions. Orders arrive after the SKU's modeled supplier lead time of 3–8 days. End-of-day stock incurs a holding charge. Unfilled demand is treated as a lost sale at the assumed retail price. That gives an estimate of gross revenue at risk, and the combined cost objective uses that proxy. Costs exclude merchandise purchases and terminal stock valuation. The M5 run would use observed retail sales as a demand proxy and the same simulated cost assumptions.

### Outputs

The [reference metrics](benchmark/metrics.json), [target checks](benchmark/targets.csv) and [inventory cost chart](benchmark/inventory_costs.png) are included in the repository. A benchmark run writes the complete set below.

![A 30-day demand forecast and the corresponding reorder dates for an example SKU](benchmark/forecast_and_reorders.png)

| File | Contents |
|---|---|
| `outputs/metrics.json` | Dates, test scores by model and horizon, validation tuning grid, inventory results and target checks |
| `outputs/targets.csv` | Screenshot targets and measured results |
| `outputs/forecasts.csv.gz` | Every included SKU and day in the 30-day holdout, with predicted and actual units |
| `outputs/reorder_plan.csv.gz` | Simulated order date, SKU, quantity, lead time and expected receipt date |
| `outputs/inventory_daily.csv` | Portfolio demand, orders, arrivals, stock and unmet demand by day |
| `outputs/forecast_and_reorders.png` | Actual demand, forecast and reorder dates for one high-volume SKU |
| `outputs/inventory_costs.png` | Cost comparison across the three policies |

## What you can say in an interview

> I built a Python pipeline for fixed-origin 14- and 30-day forecasts, then fed those forecasts into a lead-time-aware reorder simulator. I selected the pooled model on a validation window, evaluated it on a later holdout, and compared inventory policies on exactly the same demand. I used a reproducible synthetic retail scenario, so the savings are simulation outcomes. The largest saving is relative to a baseline that freezes its demand estimate, and I included a weekly baseline that updates from recent sales to check sensitivity to that choice.

Synthetic demand contains seasonality that the models are designed to capture. Real-world results will depend on sales history, promotions, supplier lead-time variability, stock availability and cost inputs.
