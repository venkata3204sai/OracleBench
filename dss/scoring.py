"""Decision method: turn the 16 raw criterion values into one score per model and rank the models.

OWNER: Chandra Venkata Sai Sarika
STATUS: normalize() and rank_models() (weighted sum) done. PROFILES still to tune.

CONTRACT (tests/test_contracts.py checks it):
    to_wide(results_long) -> DataFrame index=model_name, columns=criterion keys, raw values
    normalize(raw_wide)   -> same shape, every value in 0..1, 1 = best (direction already flipped)
    rank_models(results_long, weights) -> DataFrame [model_name, score, rank] sorted best first, score in 0..1
    PROFILES: preset weight sets {profile name: {criterion key: weight 0..5}}
"""
from __future__ import annotations

import pandas as pd

from dss.evaluate import CRITERIA_KEYS, HIGHER_IS_BETTER

DEFAULT_WEIGHT = 1.0
# Preset priorities for typical users (weights 0..5; criteria not listed get DEFAULT_WEIGHT).
# TODO (Chandra): tune these and explain each profile in the report.
PROFILES: dict[str, dict[str, float]] = {
    "Balanced": {},
    "Day trader (speed + direction)": {"accuracy": 5, "precision": 3, "f1": 3, "inference_ms": 5, "rmse": 2},
    "Analyst (trust + explainability)": {
        "interpretability": 5, "robustness_drop": 4, "overfit_gap": 4, "r2": 3, "outlier_ratio": 3,
    },
}


def profile_weights(profile: str) -> dict[str, float]:
    weights = {k: DEFAULT_WEIGHT for k in CRITERIA_KEYS}
    weights.update(PROFILES[profile])
    return weights


def to_wide(results_long: pd.DataFrame) -> pd.DataFrame:
    wide = results_long.pivot_table(index="model_name", columns="criterion", values="value", aggfunc="last")
    return wide[[k for k in CRITERIA_KEYS if k in wide.columns]]


def normalize(raw_wide: pd.DataFrame) -> pd.DataFrame:
    """STATUS: DONE. Min-max per criterion; flipped where lower is better; all-equal column -> 1.0 for everyone."""
    norm = pd.DataFrame(index=raw_wide.index)
    for col in raw_wide.columns:
        values = raw_wide[col].astype(float)
        spread = values.max() - values.min()
        if spread == 0:
            norm[col] = 1.0
            continue
        scaled = (values - values.min()) / spread
        norm[col] = scaled if HIGHER_IS_BETTER[col] else 1 - scaled
    return norm


def rank_models(results_long: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    norm = normalize(to_wide(results_long))
    # 1. one weight per criterion (missing ones get DEFAULT_WEIGHT)
    w = pd.Series({c: weights.get(c, DEFAULT_WEIGHT) for c in norm.columns})
    # 2. if all weights are 0, use equal weights instead
    if w.sum() == 0:
        w[:] = 1
    # 3. weighted sum, divided by total weight
    score = norm.mul(w, axis=1).sum(axis=1) / w.sum()
    ranking = (
        pd.DataFrame({"model_name": norm.index, "score": score.values})
        .sort_values("score", ascending=False)
        .reset_index(drop=True)
    )
    ranking["rank"] = range(1, len(ranking) + 1)
    return ranking


# TODO (Chandra, if time allows; strong point for the report):
# def sensitivity(results_long, weights, criterion) -> how far the weight of `criterion` must move before the
#   recommended model changes. Shows the user how stable the recommendation is.
