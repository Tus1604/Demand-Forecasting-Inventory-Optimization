# Demand Forecasting & Inventory Optimization

A Python project that forecasts daily demand across 5,100 SKUs and tests how forecast-driven replenishment changes inventory costs. It includes a reproducible synthetic scenario, a backtest on the public M5 retail dataset, and a lead-time-aware reorder simulator.

## Run it

Use Python 3.11–3.13. From this folder, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-full.txt
python run.py --mode full
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. On macOS, XGBoost may require OpenMP. See the [XGBoost installation guide](https://xgboost.readthedocs.io/en/stable/install.html).

Full mode scores XGBoost, pooled ridge and a seasonal average across the complete panel. It also compares Prophet and ARIMA with the pooled models on a 12-SKU pilot sampled across sales volumes. The forecast model is selected on validation data. To run the lighter configuration, install `requirements.txt` and run `python run.py`. It substitutes scikit-learn histogram gradient boosting for XGBoost and skips Prophet. For a short smoke run, add `--skus 100 --out outputs-smoke`.

### Observed retail data

Download the [M5 competition data ZIP](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data), or the [archive used by Nixtla's dataset loader](https://github.com/Nixtla/m5-forecasts/blob/main/datasets/m5.zip), and pass its local path:

```bash
python run.py --mode full --m5-zip /path/to/m5.zip --out outputs-m5
```

The adapter selects item–store series by a stable hash of their IDs. An item sold in multiple stores gives multiple series. M5 uses event dates from its calendar. Optional `--weather-csv` accepts `date,region,temperature_c` with daily temperatures for every selected state and sales date. The M5 benchmark uses observed retail sales and known calendar events. The synthetic scenario includes generated temperatures. For a weather-enabled M5 run, supply a state-level temperature file.

## Results

### Full model run

[View the passing GitHub Actions run and download its artifacts](https://github.com/Tus1604/Demand-Forecasting-Inventory-Optimization/actions/runs/46329274993).

| Measure | Target | Synthetic retail scenario | M5 observed retail sales |
|---|---:|---:|---:|
| Forecast series | 5,000+ | 5,100 unique SKUs | 5,100 item–store series |
| 30-day high-volume score (100% − MAPE) | ≥92% | **93.76%** (6.24% MAPE) | **37.63%** (62.37% MAPE) |
| Holding cost reduction vs. fixed weekly policy | ≥15% | **55.81%** | **−0.64%** |
| Stockout lost revenue reduction vs. fixed weekly policy | ≥10% | **97.16%** | **60.16%** |
| Pooled model selected on validation | | XGBoost | Pooled ridge |

The three percentage targets were met on the synthetic benchmark. The M5 backtest met the stockout loss target. Its holding costs rose 0.64%, and its forecast error exceeded the target. Both inventory results use simulated lead times and costs.

### Local reference run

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

## Project files

Start with [run.py](run.py). The `main()` function follows the project in order, from loading data to saving results.

| File | What it does |
|---|---|
| [data.py](data.py) | Generates sample demand or loads M5 sales, calendar and weather |
| [forecasting.py](forecasting.py) | Builds forecasting features, fits the models and calculates error |
| [inventory.py](inventory.py) | Simulates daily stock, incoming deliveries and reorder decisions |
| [reports.py](reports.py) | Writes the metrics, forecasts and reorder CSVs |
| [plots.py](plots.py) | Draws the forecast and inventory cost charts |
| [benchmark/](benchmark/) | Contains example results from the local run |

## How the pipeline works

1. **Create the input panel.** Generate 1,160 days of demand with product segments, four regional temperature series, known holiday dates, different weekly patterns and demand noise. The final model training history spans 1,070 days.
2. **Build features at each forecast origin.** Use recent SKU-level demand averages, variability, weekday averages, seasonality from the previous year, product segment, regional temperature climatology and holiday flags. Compute climate estimates using temperatures observed before each forecast date. Train on sampled SKU-date rows across historical origins. Forecast the next 14 and 30 days directly from that history.
3. **Choose the pooled model on validation.** The high-volume cohort is the top 20% of SKUs by average sales in the 90 days before validation. Freeze this cohort, select a model on a 30-day portion of the 60-day validation window and refit using all history before the held-out test. Score the first 14 and 30 days of the test from a single origin. Daily MAPE averages percentage errors over SKU-days with positive actual demand. WAPE includes absolute errors on zero-demand days.
4. **Choose inventory policy settings on validation.** The static baseline checks inventory weekly and orders up to a target based on the 56-day average frozen at the start of the simulation. A second weekly baseline updates that average using previously realized demand. The forecast-driven policy reviews daily, uses forecast demand through the supplier lead time to set the trigger and uses economic order quantity to choose a target stock level. It refreshes its forecast every 30 days. Grid search picks the safety buffer for each policy and the lot size multiplier for the forecast-driven policy, using the sum of modeled costs. A fixed freight fee per order encourages batching. The amount paid for shipping also includes a unit fee.
5. **Replay 90 held-out days.** The policies share the same initial stock, demand and cost assumptions. Orders arrive after the SKU's modeled supplier lead time of 3–8 days. End-of-day stock incurs a holding charge. Unfilled demand is treated as a lost sale at the assumed retail price. That gives an estimate of gross revenue at risk, and the combined cost objective uses that proxy. Costs exclude merchandise purchases and terminal stock valuation. The M5 run uses observed retail sales as a demand proxy and the same simulated cost assumptions.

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

## Limitations

Synthetic demand contains seasonality that the models are designed to capture. Real-world results will depend on sales history, promotions, supplier lead-time variability, stock availability and cost inputs.
