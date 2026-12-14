# Report sections: Murli (draft)

Sections 4, 5 and 7 of `OUTLINE.md`. The numbers below come from the current code and data; the
bullet points under "Facts" are notes to turn into prose, then delete.

---

## 4. Data

*To write: source, period, size, cleaning, missing minutes.*

Facts:
- Source: Binance public archive (data.binance.vision), BTC/USDT spot, 1-minute candles. Free, no API
  key, reproducible. Say why it replaced the proposal's sources.
- Period: 2026-09-01 00:00 to 2026-10-31 23:59 UTC (two months), 87,840 candles.
- Close price range: 75,064.90 to 87,348.89 USDT.
- Cleaning (`clean_prices`): sort, drop duplicate timestamps, remove invalid candles (non-positive
  prices, high < low, high/low not containing open/close), reindex to a full 1-minute grid, fill missing
  minutes with the previous close and volume 0.
- Result on this data: 0 missing minutes filled, 0 invalid candles removed (the archive was complete).
  The cleaning still matters: without the full grid, `shift(-15)` would not mean "15 minutes ahead".
- Features (`build_features`), 12, using only data up to time t:
  - lagged returns: `ret_1`, `ret_5`, `ret_15`, `ret_60` (% change)
  - moving-average gaps: `ma_gap_5`, `ma_gap_15`, `ma_gap_60` (% above/below the moving average)
  - volatility: `volatility_15`, `volatility_60` (rolling std of 1-minute returns)
  - `rsi_14` (Relative Strength Index)
  - `volume_change` (volume / 60-minute average volume)
  - `hour` (UTC hour of day)
- Target: % change of the close 15 minutes ahead.
- After dropping the first 60 minutes (feature warm-up) and the last 15 (no target): 87,765 rows.
- Leakage check: `test_features_do_not_peek_into_the_future` in `tests/test_contracts.py`.

## 5. Database

*To write: the 5 tables and why raw data, features and results are kept apart.*

Facts:
- SQLite file `data/dss.sqlite`, created by `run_pipeline.py`.

| Table | Contents |
|---|---|
| PriceData | timestamp, open, high, low, close, volume, source |
| Features | timestamp, close, feature columns, target |
| ModelRuns | run_id, model_name, trained_at, hyperparameters (JSON), train_time_s, n_train |
| EvaluationResults | run_id, model_name, criterion, value (4 models × 16 criteria = 64 rows) |
| Predictions | timestamp, model_name, close, actual, predicted (test set, for the charts) |

- Why separate: raw data stays untouched; features can be rebuilt; results are stored in long format
  (one row per model and criterion), so adding a criterion needs no schema change; the dashboard only
  reads from the database and never retrains.

## 7. Knowledge base

*To write: expert scores with reasons; rule table.*

Expert scores (1 = worst, 5 = best), used for criteria 14 and 16:

| Model | Interpretability | Ease of implementation | Reason (to write) |
|---|---:|---:|---|
| Linear Regression | 5 | 5 | |
| Random Forest | 3 | 4 | |
| XGBoost | 2 | 3 | |
| LightGBM | 2 | 3 | |

Rules (`apply_rules`), applied after the weighted-sum ranking:

| ID | Condition | Action | Reason (to write) |
|---|---|---|---|
| R1 | Best direction accuracy of all models < 0.52 | Warn that no model clearly beats a coin flip | |
| R2 | Speed weight ≥ 4 and ≥ interpretability weight, and top two scores within 0.03 | Recommend the faster of the top two | |
| R3 | Interpretability weight ≥ 4 and > speed weight, and Linear Regression within 0.05 of the top score | Recommend Linear Regression | |
| R4 | Recommended model's RMSE > 1.2 × the lowest RMSE | Warn about the higher prediction error | |

Which rules fired on the real results:
- Balanced: R1. Day trader: R1. Analyst: R1, R3 (Linear Regression was already first).
- R2 never fires with the preset profiles (no profile sets speed ≥ 4); it fires when the user moves the
  speed slider to 4 or more and the top two are close.
- R4 does not fire, because the recommended model (Linear Regression) has the lowest RMSE.
