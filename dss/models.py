"""Model base: the candidate ML models the DSS compares.

OWNER: Vivall Merugu
STATUS: STUB. The chronological split is done; only Linear Regression is in get_models().

CONTRACT (tests/test_contracts.py checks it):
    chronological_split(df)        -> (train_df, test_df); every test timestamp is after every train timestamp
    get_models()                   -> dict {model name: unfitted estimator}; names must come from config.MODEL_NAMES
    train_models(X_train, y_train) -> dict {model name: TrainedModel}
Each estimator must have .fit(X, y) and .predict(X) (any scikit-learn-style model works).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dss.config import HORIZON_MIN, TEST_SIZE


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
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        # TODO (Vivall): add the other three with sensible starting settings, e.g.
        #   "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=50,
        #                                         n_jobs=-1, random_state=RANDOM_SEED),
        #   "XGBoost": XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, ...),
        #   "LightGBM": LGBMRegressor(n_estimators=300, num_leaves=31, learning_rate=0.05, verbose=-1, ...),
        # Keep max_depth/min_samples_leaf conservative: 1-minute crypto data is very noisy, so deep trees overfit.
    }


def train_models(X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, TrainedModel]:
    trained = {}
    for name, estimator in get_models().items():
        start = time.perf_counter()
        estimator.fit(X_train, y_train)
        trained[name] = TrainedModel(
            name=name,
            estimator=estimator,
            params={},  # TODO (Vivall): store the hyperparameters used / found by tuning
            train_time_s=time.perf_counter() - start,
        )
    # TODO (Vivall): tune Random Forest, XGBoost and LightGBM with RandomizedSearchCV
    #   using cv=TimeSeriesSplit(n_splits=3) (NOT normal k-fold: it would train on the future).
    #   Keep n_iter small (~10) so the pipeline still finishes in a few minutes.
    #   Report train_time_s for the final fit only, so the cost criterion is fair between models.
    return trained
