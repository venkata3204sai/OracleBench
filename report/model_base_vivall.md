# Section 6: Model Base — Draft & Implementation Notes (Vivall Merugu)

> Separate file for Vivall's report section and checklist status so shared files (`TASKS.md`, `report/OUTLINE.md`) stay untouched and merge-conflict-free until Dheeraj assembles the final report.

---

## 1. Prediction Formulation (`% change` vs. Raw Price)

In `dss/config.py`, the prediction horizon is fixed at `HORIZON_MIN = 15` minutes, and the target is defined as the percentage change of the closing price:

$$\text{target}_t = \left(\frac{\text{close}_{t + 15}}{\text{close}_t} - 1\right) \times 100$$

Predicting percentage change rather than raw BTC/USDT price solves two problems:
1. **Tree-model extrapolation:** Tree ensembles (`Random Forest`, `XGBoost`, `LightGBM`) predict weighted averages of training target values and cannot extrapolate if Bitcoin trades above or below the price range seen during training.
2. **Trivial persistence illusion:** On raw 1-minute prices, predicting "no change" already achieves $R^2 \approx 0.999$, masking real differences between algorithms. Predicting percentage change exposes genuine forecast skill, while the sign of the predicted change ($\hat{y} > 0$) gives up/down direction metrics (`accuracy`, `precision`, `recall`, `f1`) from the same regression model.

---

## 2. Chronological Split and Anti-Leakage Measures

Time-series financial data cannot be randomly shuffled without leaking future market regimes into training. `chronological_split` (`dss/models.py`) enforces strict temporal ordering:

- **Train / Test ratio:** Oldest 80% for training (`TEST_SIZE = 0.2`), newest 20% for testing.
- **Boundary gap (`gap = 15` rows):** The final `HORIZON_MIN` (`15`) rows immediately before the split cutoff are removed from the training set because their 15-minute-ahead targets use closing prices inside the test window.
- **Observed split (12-feature run):**
  - Training: `2026-09-01 01:00:00+00:00` → `2026-10-19 18:56:00+00:00` (`70,197` rows)
  - Test: `2026-10-19 19:12:00+00:00` → `2026-10-31 23:44:00+00:00` (`17,553` rows)
  - Training now starts at 01:00 rather than 00:05 because the 60-minute features (`ret_60`, `ma_gap_60`, `volatility_60`, `volume_change`) need one hour of history before their first valid value.

---

## 3. Candidate Models and Conservative Hyperparameter Settings

Four diverse regression families are configured in `get_models()` (`dss/models.py`), all using `RANDOM_SEED = 42`:

| Model | Library / Estimator | Why Included | Conservative Starting / Search Constraints |
|---|---|---|---|
| **Linear Regression** | `make_pipeline(StandardScaler(), LinearRegression())` | Fast, fully interpretable linear baseline | Standardized inputs (`with_mean=True, with_std=True`), `fit_intercept=True` |
| **Random Forest** | `RandomForestRegressor` | Non-linear bagging ensemble robust to outliers | Shallow depth (`max_depth` ∈ `{4, 6, 8, 10}`), large leaves (`min_samples_leaf` ∈ `{25, 50, 100, 150}`) |
| **XGBoost** | `XGBRegressor(tree_method="hist")` | Regularized depth-wise gradient boosting | Shallow trees (`max_depth` ∈ `{3..6}`), low learning rate (`0.02..0.1`), subsampling (`0.7..0.9`), `min_child_weight` ∈ `{10, 30, 50}` |
| **LightGBM** | `LGBMRegressor` | Fast leaf-wise gradient boosting for tabular data | Bounded leaves/depth (`num_leaves` ∈ `{15..47}`, `max_depth` ∈ `{4, 5, 6, -1}`), `min_child_samples` ∈ `{25..150}`, subsampling (`0.7..0.9`) |

Because 1-minute cryptocurrency returns have a very low signal-to-noise ratio, unconstrained trees easily memorize noise; restricting tree depth and minimum leaf/child sizes limits overfitting.

---

## 4. Hyperparameter Tuning & Fair Runtime Accounting

In `train_models()` (`dss/models.py`):
- **Cross-validation:** `RandomizedSearchCV` (`n_iter = 8`, `scoring = "neg_root_mean_squared_error"`) uses `cv = TimeSeriesSplit(n_splits=3)` rather than standard k-fold CV so validation folds always occur strictly after their training folds.
- **Fair timing (`train_time_s`):** `RandomizedSearchCV` runs with `refit = False` to select the best parameter set from `cv_results_`. An unfitted `clone` of the estimator is configured with those parameters, and `train_time_s` measures **only** the final `.fit(X_train, y_train)` call. This ensures the evaluation engine's timing/cost comparison with `Linear Regression` is fair and `sklearn.base.clone(trained.estimator)` works cleanly downstream.
- **Persistence:** `_extract_params()` records the exact hyperparameters used in `TrainedModel.params`, stored as JSON in the `ModelRuns` SQLite table.

---

## 5. Naive `"No Change"` (`0%`) Baseline & Pipeline Results

`run_pipeline.py` (`naive_baseline_metrics`) evaluates a naive constant `0%` prediction on the same test set for comparison. Results below are from the full pipeline run with all 12 features from `dss/features.py` (`116s` total runtime, `87,765` feature rows):

| Model | Tuned / Effective Hyperparameters (`ModelRuns`) | Final Fit Time | Direction Accuracy | RMSE (% chg) | MAE (% chg) |
|---|---|---:|---:|---:|---:|
| **Linear Regression** | `standard_scaler=True, fit_intercept=True` | `0.07s` | `0.514` | `0.1807` | `0.1220` |
| **Random Forest** | `n_estimators=150, max_depth=8, min_samples_leaf=150, max_features="sqrt"` | `3.30s` | `0.502` | `0.1813` | `0.1223` |
| **XGBoost** | `n_estimators=350, max_depth=4, learning_rate=0.02, subsample=0.8, colsample_bytree=0.8, min_child_weight=10` | `1.88s` | `0.507` | `0.1822` | `0.1224` |
| **LightGBM** | `n_estimators=150, num_leaves=31, max_depth=4, learning_rate=0.05, min_child_samples=50, subsample=0.7, colsample_bytree=1.0` | `0.37s` | `0.506` | `0.1818` | `0.1225` |
| **Naive (`0% change`)** | Constant `0.0` prediction | — | `0.519` | `0.1806` | `0.1221` |

*(Note: With `pred == 0`, `pred > 0` is always `False`, so the naive baseline's `0.519` accuracy reflects the `51.9%` share of non-positive 15-minute moves in the test period.)*

**Interpretation.** No trained model beats the naive baseline: it has the highest direction accuracy (`0.519`) and the lowest RMSE (`0.1806`), and Linear Regression only ties it on MAE (`0.1220` vs `0.1221`). The best trained model, Linear Regression, is within `0.0001` RMSE of the baseline, and the tree ensembles are slightly worse. This is consistent with 1-minute cryptocurrency returns being close to unpredictable from past prices and volume alone. The DSS reports this openly: knowledge-base rule R1 warns the user whenever no model's direction accuracy reaches `0.52`.

---

## 6. Vivall's Checklist Summary (`TASKS.md`)

- [x] Added Random Forest, XGBoost, LightGBM to `get_models()` with conservative settings (`dss/models.py`)
- [x] Added `RandomizedSearchCV` + `TimeSeriesSplit(n_splits=3)`, `N_TUNING_ITER = 8` (`dss/models.py`)
- [x] Stored effective hyperparameters in `TrainedModel.params` -> `ModelRuns` (`dss/models.py`)
- [x] Verified full pipeline completes in under ~5 minutes (`116s` observed with all 12 features)
- [x] Added naive `"no change"` (`0%`) baseline comparison (`run_pipeline.py`)
- [x] Drafted Model Base report notes (`report/model_base_vivall.md`)
