"""Evaluation engine: measures every model on the 16 criteria.

OWNER: Chandra Venkata Sai Sarika
STATUS: DONE. All 16 criteria are measured (14 and 16 come from the expert scores in the knowledge base).

CONTRACT (tests/test_contracts.py checks it):
    CRITERIA: the 16 criteria (key, label, higher_is_better). Keys are used in the DB, scoring, rules and app.
    evaluate_model(trained, X_train, y_train, X_test, y_test, close_test) -> dict {criterion key: float}
        - must contain every key in CRITERIA, every value a finite float
    PLACEHOLDER_CRITERIA: keys that still return fake numbers. The app shows a warning while it isn't empty.
        Remove a key from this set when you implement it.

Units: target / predictions are % change 15 min ahead. close_test is the price at time t (to rebuild prices).
"""
from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from dss.knowledge_base import EXPERT_SCORES
from dss.models import TrainedModel
from dss.config import RANDOM_SEED

# key, label shown in the app, higher_is_better
CRITERIA = [
    ("accuracy", "Direction accuracy", True),
    ("rmse", "RMSE (% change)", False),
    ("mae", "MAE (% change)", False),
    ("mape", "MAPE (price, %)", False),
    ("r2", "R-squared", True),
    ("precision", "Precision (up)", True),
    ("recall", "Recall (up)", True),
    ("f1", "F1-score (up)", True),
    ("inference_ms", "Inference time (ms / 1000 rows)", False),
    ("overfit_gap", "Overfitting risk (test - train RMSE)", False),
    ("robustness_drop", "Accuracy drop on noisy/missing data", False),
    ("outlier_ratio", "Error on big moves / normal error", False),
    ("data_needed", "Share of training data needed", False),
    ("interpretability", "Interpretability (expert 1-5)", True),
    ("compute_cost", "Computational cost (MB·s)", False),
    ("ease_of_implementation", "Ease of implementation (expert 1-5)", True),
]
CRITERIA_KEYS = [c[0] for c in CRITERIA]
CRITERIA_LABELS = {c[0]: c[1] for c in CRITERIA}
HIGHER_IS_BETTER = {c[0]: c[2] for c in CRITERIA}

# Keys that still return fake numbers (empty: everything is measured). The app warns while it isn't empty.
PLACEHOLDER_CRITERIA = set()


def evaluate_model(
    trained: TrainedModel,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    close_test: pd.Series,
) -> dict[str, float]:
    model = trained.estimator

    start = time.perf_counter()
    pred = np.asarray(model.predict(X_test))
    inference_ms = (time.perf_counter() - start) * 1000 / len(X_test) * 1000

    y = np.asarray(y_test)
    actual_up, pred_up = y > 0, pred > 0
    close = np.asarray(close_test)
    actual_price = close * (1 + y / 100)
    pred_price = close * (1 + pred / 100)

    results = {
        # 1-8: prediction quality on the test set
        "accuracy": float(np.mean(actual_up == pred_up)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": float(mean_absolute_error(y, pred)),
        "mape": float(np.mean(np.abs(pred_price - actual_price) / actual_price) * 100),
        "r2": float(r2_score(y, pred)),
        "precision": float(precision_score(actual_up, pred_up, zero_division=0)),
        "recall": float(recall_score(actual_up, pred_up, zero_division=0)),
        "f1": float(f1_score(actual_up, pred_up, zero_division=0)),
        # 9: speed
        "inference_ms": float(inference_ms),
        # 14, 16: expert scores from the knowledge base
        "interpretability": float(EXPERT_SCORES[trained.name]["interpretability"]),
        "ease_of_implementation": float(EXPERT_SCORES[trained.name]["ease_of_implementation"]),
    }

    # ---- 10-13, 15: reliability and cost --------------------------------
    # 10 overfit_gap: RMSE on test minus RMSE on train (predict X_train too). Bigger gap = more overfitting.
    pred_train = model.predict(X_train)
    train_rmse = float(np.sqrt(mean_squared_error(y_train, pred_train)))
    results["overfit_gap"] = results["rmse"] - train_rmse
    # 11 robustness_drop: copy X_test, add Gaussian noise (5% of each column's std) and set 5% of values
    #    to NaN then fill them (e.g. forward-fill); accuracy(clean) - accuracy(noisy). Use a fixed random seed.
    rng = np.random.default_rng(RANDOM_SEED)
    X_noisy = X_test.copy()
    X_noisy = X_noisy + rng.normal(0, 1, size=X_noisy.shape) * (0.05 * X_test.std().values)
    holes = rng.random(X_noisy.shape) < 0.05
    X_noisy = X_noisy.mask(holes).ffill().bfill()
    pred_noisy = np.asarray(model.predict(X_noisy))
    acc_noisy = float(np.mean(actual_up == (pred_noisy > 0)))
    results["robustness_drop"] = results["accuracy"] - acc_noisy
    # 12 outlier_ratio: MAE on the 5% of test rows with the biggest |y| divided by MAE on the rest.
    err = np.abs(y - pred)
    cutoff = np.quantile(np.abs(y), 0.95)
    big = np.abs(y) >= cutoff
    if big.all() or not big.any():
        results["outlier_ratio"] = 1.0  # all moves the same size: nothing to compare
    else:
        results["outlier_ratio"] = float(err[big].mean() / max(err[~big].mean(), 1e-12))
    # 13 data_needed: refit a copy of the model (sklearn.base.clone) on the last 10/25/50/100% of the
    #    training data; smallest share whose test accuracy reaches 95% of the full-data accuracy.
    full_acc = results["accuracy"]
    results["data_needed"] = 1.0
    for share in [0.10, 0.25, 0.50]:
        n = int(len(X_train) * share)
        small_model = clone(model).fit(X_train.iloc[-n:], y_train.iloc[-n:])
        acc = float(np.mean(actual_up == (small_model.predict(X_test) > 0)))
        if acc >= 0.95 * full_acc:
            results["data_needed"] = share
            break
    # 15 compute_cost: training time (s) x peak memory (MB) during a refit = MB-seconds, like cloud
    #    "GB-second" billing. Time comes from the original fit (tracemalloc slows the refit down).
    tracemalloc.start()
    clone(model).fit(X_train, y_train)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / 1_000_000
    results["compute_cost"] = float(trained.train_time_s * peak_mb)

    return results