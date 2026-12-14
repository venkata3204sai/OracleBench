"""Model base: the candidate ML models the DSS compares.

OWNER: Vivall Merugu
STATUS: DONE. All 4 models with TimeSeriesSplit RandomizedSearchCV tuning.

CONTRACT (tests/test_contracts.py checks it):
    chronological_split(df)        -> (train_df, test_df); every test timestamp is after every train timestamp
    get_models()                   -> dict {model name: unfitted estimator}; names must come from config.MODEL_NAMES
    train_models(X_train, y_train) -> dict {model name: TrainedModel}
Each estimator must have .fit(X, y) and .predict(X) (any scikit-learn-style model works).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from dss.config import HORIZON_MIN, RANDOM_SEED, TEST_SIZE

N_TUNING_ITER = 8
CV_SPLITS = 3

PARAM_DISTRIBUTIONS: dict[str, dict[str, list]] = {
    "Random Forest": {
        "n_estimators": [100, 150, 200],
        "max_depth": [4, 6, 8, 10],
        "min_samples_leaf": [25, 50, 100, 150],
        "max_features": ["sqrt", 0.5, 0.8],
    },
    "XGBoost": {
        "n_estimators": [150, 250, 350],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.02, 0.05, 0.08, 0.1],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 1.0],
        "min_child_weight": [10, 30, 50],
    },
    "LightGBM": {
        "n_estimators": [150, 250, 350],
        "num_leaves": [15, 23, 31, 47],
        "max_depth": [4, 5, 6, -1],
        "learning_rate": [0.02, 0.05, 0.08, 0.1],
        "min_child_samples": [25, 50, 100, 150],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 1.0],
    },
}


@dataclass
class TrainedModel:
    name: str
    estimator: object                     # fitted model with .predict()
    params: dict = field(default_factory=dict)  # the hyperparameters actually used (stored in ModelRuns)
    train_time_s: float = 0.0


def chronological_split(df: pd.DataFrame, test_size: float = TEST_SIZE, gap: int = HORIZON_MIN):
    """STATUS: DONE. Oldest (1 - test_size) of rows = train, newest test_size = test. Never shuffled.

    The last `gap` training rows are dropped: their targets use prices that fall inside the
    test period, which would leak test information into training.
    """
    cut = int(len(df) * (1 - test_size))
    train = df.iloc[: max(cut - gap, 0)]
    test = df.iloc[cut:]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def get_models() -> dict[str, object]:
    """Return the four candidate estimators with conservative defaults for noisy 1-minute data."""
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=50,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=250,
            num_leaves=31,
            max_depth=5,
            learning_rate=0.05,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=RANDOM_SEED,
            verbose=-1,
        ),
    }


def _extract_params(name: str, estimator: object) -> dict:
    """Return JSON-serialisable hyperparameters actually used by the fitted estimator."""
    if name not in PARAM_DISTRIBUTIONS:
        lr = estimator.named_steps["linearregression"]
        return {"standard_scaler": True, "fit_intercept": bool(lr.fit_intercept)}

    all_params = estimator.get_params()
    keys = list(PARAM_DISTRIBUTIONS[name]) + ["random_state"]
    if "tree_method" in all_params:
        keys.append("tree_method")
    return {k: all_params[k] for k in keys if k in all_params}


def _tune_estimator(name: str, estimator: object, X_train: pd.DataFrame, y_train: pd.Series) -> object:
    """Tune tree-based estimators with chronological CV, returning an unfitted clone."""
    # TimeSeriesSplit avoids training on future observations; refit=False keeps final fit timing separate.
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=PARAM_DISTRIBUTIONS[name],
        n_iter=N_TUNING_ITER,
        cv=TimeSeriesSplit(n_splits=CV_SPLITS),
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_SEED,
        n_jobs=1,
        refit=False,
    )
    search.fit(X_train, y_train)
    best_idx = int(np.argmin(search.cv_results_["rank_test_score"]))
    best_params = search.cv_results_["params"][best_idx]
    return clone(estimator).set_params(**best_params)


def train_models(X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, TrainedModel]:
    """Tune (where applicable), fit each model on X_train/y_train, and time only the final fit."""
    trained = {}
    for name, estimator in get_models().items():
        if name in PARAM_DISTRIBUTIONS:
            estimator = _tune_estimator(name, estimator, X_train, y_train)

        start = time.perf_counter()
        estimator.fit(X_train, y_train)
        train_time_s = time.perf_counter() - start

        trained[name] = TrainedModel(
            name=name,
            estimator=estimator,
            params=_extract_params(name, estimator),
            train_time_s=train_time_s,
        )
    return trained
