# OracleBench

A decision support system that helps a trader or analyst pick the best machine learning model for
predicting Bitcoin **15 minutes ahead**. It trains four models (Linear Regression, Random Forest,
XGBoost, LightGBM) on 1-minute BTC/USDT data and scores each one on **16 criteria**. It then ranks the
models with a **weighted sum** of the user's priorities, and **if-then rules** adjust and explain the
recommendation.

```
data/raw/btcusdt_1m.csv ─► features ─► 4 models ─► 16 criteria ─► SQLite ─► Streamlit dashboard
   (Binance, free)                                 weights + rules ─► recommendation
```

## Features

- **Data pipeline:** two months of 1-minute BTC/USDT candles from Binance's public archive. Missing
  minutes are filled on a full 1-minute grid and invalid candles are removed.
- **12 engineered features** using only past data: lagged returns, moving-average gaps, rolling
  volatility, RSI(14), volume change and hour of day.
- **Model base:** four regressors, tuned with `RandomizedSearchCV` and `TimeSeriesSplit` so that
  validation never trains on the future.
- **16 evaluation criteria:** direction (accuracy, precision, recall, F1), error size (RMSE, MAE,
  MAPE, R²), speed and cost (inference time, compute cost), reliability (overfitting gap, robustness to
  noise, outlier ratio), data needed, and expert scores for interpretability and ease of implementation.
- **Decision method:** min-max normalisation and a weighted sum, with three preset user profiles
  (Balanced, Day trader, Analyst) and a slider per criterion.
- **Knowledge base:** if-then rules (R1–R4) that warn when no model beats a coin flip, favour a faster
  or more interpretable model when the user asks for it, and flag a large error gap.
- **Dashboard:** weighted-score bar chart, normalised heatmap, radar chart of the top models, predicted
  vs actual price, and a plain-language "How does this work?" section.

## Results

Test set: the last 20% of the period (17,553 minutes, 19–31 October 2026), never shuffled.

| Model | Direction accuracy | RMSE (% change) | MAE (% change) | Final fit time |
|---|---:|---:|---:|---:|
| Linear Regression | 0.514 | 0.1807 | 0.1220 | 0.07 s |
| Random Forest | 0.502 | 0.1813 | 0.1223 | 3.30 s |
| XGBoost | 0.507 | 0.1822 | 0.1224 | 1.88 s |
| LightGBM | 0.506 | 0.1818 | 0.1225 | 0.37 s |
| Naive "no change" baseline | 0.519 | 0.1806 | 0.1221 | – |

Linear Regression is recommended for all three profiles. No model beats the naive baseline in a
meaningful way, which matches how hard it is to predict 15-minute crypto moves from past prices
alone. The system says so: rule R1 warns the user whenever no model's direction accuracy reaches 52%.

## Setup

Needs git and either conda (Anaconda/Miniconda) or Python 3.11+.

```bash
git clone <repo-url>
cd OracleBench
```

**With conda** (recommended):
```bash
conda env create -f environment.yml
conda activate oraclebench
```

**Or with a plain virtual environment:**
```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python run_pipeline.py        # data -> features -> train -> evaluate -> data/dss.sqlite  (about 2 min)
streamlit run dss/app.py      # opens the dashboard in your browser
pytest                        # unit and interface tests
```

The price data is already in `data/raw/`, so no internet is needed. To download it again:
`python run_pipeline.py --download`. The months are set in `dss/config.py`.

If you open the app before running the pipeline, it shows demo results (`data/sample_results.csv`)
and a warning.

## Project layout

| File | What it does |
|---|---|
| `dss/config.py` | Shared settings: horizon, paths, model names |
| `dss/data_loader.py` | Download/load Binance 1-minute data |
| `dss/db.py` | SQLite tables + save/load helpers |
| `dss/features.py` | Cleaning, 12 features, target |
| `dss/models.py` | The 4 models, chronological split, time-series tuning |
| `dss/evaluate.py` | Measures the 16 criteria |
| `dss/scoring.py` | Normalising, weighted sum, user profiles |
| `dss/knowledge_base.py` | Expert scores + if-then rules |
| `dss/app.py` | Streamlit dashboard |
| `run_pipeline.py` | Runs the whole back end |
| `tests/` | Interface tests between modules, and unit tests for criteria, scoring and rules |
| `report/` | Write-up of the design and results |

## Database (SQLite, `data/dss.sqlite`)

| Table | Contents |
|---|---|
| PriceData | timestamp, open, high, low, close, volume, source |
| Features | timestamp, close, feature columns…, target |
| ModelRuns | run_id, model_name, trained_at, hyperparameters (JSON), train_time_s, n_train |
| EvaluationResults | run_id, model_name, criterion, value (4 models × 16 criteria = 64 rows) |
| Predictions | timestamp, model_name, close, actual, predicted (test set, for charts) |

## Key design decisions

- **Target = % change, not price.** Tree models can't predict prices outside the range they were
  trained on. Also, a "price stays the same" guess already scores R² ≈ 0.999 on raw prices, which
  hides real differences between models. The app turns the % change back into a price for display.
- **Chronological split, never shuffled.** Test = last 20% of time. The 15 rows just before the split
  are dropped, because their targets would use test-period prices.
- **Direction is the sign of the predicted change.** One regression model per algorithm gives both
  the error measures (RMSE, MAE, MAPE, R²) and the up/down measures (accuracy, precision, recall, F1).
- **Data source:** Binance public archive (data.binance.vision): free, no API key, reproducible.

## Future work

- Sensitivity analysis: how far a weight must move before the recommended model changes.
- More assets, longer periods and other prediction horizons.
- Order-book or sentiment features, which may carry more signal than past prices.

## Contributors

| Name | Area |
|---|---|
| Murli Mohan Sarika | Data pipeline, database, feature engineering, knowledge base |
| Vivall Merugu | Model base, hyperparameter tuning, training pipeline, baseline |
| Chandra Venkata Sai Sarika | Evaluation engine (16 criteria), decision method, user profiles |
| Sai Dheeraj Reddy Yerragundu | Streamlit dashboard and visualisations |
