# OracleBench

**DV2643 Decision Support Systems · Case 1, Objective 2 · Group 5**

A decision support system that helps a trader or analyst pick the best machine learning model for
predicting Bitcoin **15 minutes ahead**. It trains four models (Linear Regression, Random Forest,
XGBoost, LightGBM) on 1-minute BTC/USDT data and scores each one on **16 criteria**. It then ranks the
models with a **weighted sum** of the user's priorities, and **if-then rules** adjust and explain the
recommendation.

```
data/raw/btcusdt_1m.csv ─► features ─► 4 models ─► 16 criteria ─► SQLite ─► Streamlit dashboard
   (Binance, free)          (Murli)    (Vivall)     (Chandra)                (Dheeraj)
                                                    weights + rules ─► recommendation
```

## Setup (once)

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

Activate the environment every time you open a new terminal to work on the project.

## Run

```bash
python run_pipeline.py        # data -> features -> train -> evaluate -> data/dss.sqlite  (about 1-5 min)
streamlit run dss/app.py      # opens the dashboard in your browser
pytest                        # contract tests: run before every pull request
```

The price data is already in `data/raw/`, so no internet is needed. To download it again:
`python run_pipeline.py --download`. The months are set in `dss/config.py`.

If you open the app before running the pipeline, it shows **fake sample results**
(`data/sample_results.csv`) and a warning. That's on purpose, so the UI can be built in parallel.

## Project layout

| File | What it does | Owner | Status |
|---|---|---|---|
| `dss/config.py` | Shared settings: horizon, paths, model names | all | ✅ done |
| `dss/db.py` | SQLite tables + save/load helpers | Murli | ✅ done |
| `dss/data_loader.py` | Download/load Binance 1-minute data | Murli | ✅ done |
| `dss/features.py` | Cleaning + features + target | Murli | ✅ done (12 features, gap filling) |
| `dss/knowledge_base.py` | Expert scores + if-then rules | Murli | ✅ done (rules R1–R4) |
| `dss/models.py` | The 4 models, split, tuning | Vivall | ✅ done (4 models, TimeSeriesSplit tuning) |
| `run_pipeline.py` | Runs the whole back end | Vivall | ✅ done |
| `dss/evaluate.py` | Measures the 16 criteria | Chandra | ✅ done (all 16 measured) |
| `dss/scoring.py` | Normalising + weighted sum + profiles | Chandra | ✅ done (sensitivity check skipped) |
| `dss/app.py` | Streamlit dashboard | Dheeraj | ✅ done (sliders, charts, explanation) |
| `tests/test_contracts.py` | Checks that the parts still fit together | all | ✅ done |
| `tests/test_evaluate.py`, `tests/test_scoring.py` | Unit tests for the criteria and the decision method | Chandra | ✅ done |
| `report/` | Report outline, screenshots, figures | Dheeraj (+ all) | 🟡 outline |

Every stub file starts with a **CONTRACT**: the function names, inputs and outputs the other parts rely
on. Keep it, or agree a change with the group. Search for `TODO (<your name>)` to find your work.
**[TASKS.md](TASKS.md)** has each person's checklist.

## Database (SQLite, `data/dss.sqlite`)

| Table | Contents |
|---|---|
| PriceData | timestamp, open, high, low, close, volume, source |
| Features | timestamp, close, feature columns…, target |
| ModelRuns | run_id, model_name, trained_at, hyperparameters (JSON), train_time_s, n_train |
| EvaluationResults | run_id, model_name, criterion, value (4 models × 16 criteria = 64 rows) |
| Predictions | timestamp, model_name, close, actual, predicted (test set, for charts) |

## How we work with git

1. `git checkout main && git pull`
2. `git checkout -b <your-name>/<what>`, e.g. `murli/features`
3. Commit small and often. Run `pytest` before pushing.
4. Push and open a **pull request** to `main`. **One other member reviews** it, then merge.
5. Only change other people's files after asking them first (avoids merge conflicts).

## Key design decisions (also for the report)

- **Target = % change, not price.** Tree models can't predict prices outside the range they were
  trained on. Also, a "price stays the same" guess already scores R² ≈ 0.999 on raw prices, which
  hides real differences between models. The app turns the % change back into a price for display.
- **Chronological split, never shuffled.** Test = last 20% of time. The 15 rows just before the split
  are dropped, because their targets would use test-period prices.
- **Direction is the sign of the predicted change.** One regression model per algorithm gives both
  the error measures (RMSE, MAE, MAPE, R²) and the up/down measures (accuracy, precision, recall, F1).
- **Data source:** Binance public archive (data.binance.vision): free, no API key, reproducible.
  Kaggle Bitcoin 1-minute data is the backup.
