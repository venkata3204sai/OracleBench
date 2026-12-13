"""Decision method: turn the 16 raw criterion values into one score per model and rank the models.

OWNER: Chandra Venkata Sai Sarika
STATUS: DONE. normalize(), rank_models() (weighted sum) and the 3 PROFILES. Optional: sensitivity().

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
# Reasons for every weight: report section 9.3 (report/chandra_sections.md).
# The 16 criteria form 5 groups: direction (accuracy, precision, recall, f1), error size (rmse, mae, mape, r2),
# speed + cost (inference_ms, compute_cost), reliability (overfit_gap, robustness_drop, outlier_ratio,
# data_needed) and practical use (interpretability, ease_of_implementation).
PROFILES: dict[str, dict[str, float]] = {
    # Every GROUP gets the same share (20%), not every criterion: the 2-criterion groups get weight 2.
    "Balanced": {
        "inference_ms": 2, "compute_cost": 2, "interpretability": 2, "ease_of_implementation": 2,
    },
    # Acts on the up/down signal; a wrong "up" (buy) costs money; big moves are where money is made or lost.
    "Day trader (direction + big moves)": {
        "accuracy": 5, "precision": 4, "recall": 1, "f1": 2,
        "rmse": 1, "mae": 2, "mape": 0, "r2": 1,
        "inference_ms": 1, "compute_cost": 2,
        "overfit_gap": 2, "robustness_drop": 3, "outlier_ratio": 4, "data_needed": 2,
        "interpretability": 0, "ease_of_implementation": 1,
    },
    # Must explain and defend the model: trust (no overfitting, robust) and explainability come first.
    "Analyst (trust + explainability)": {
        "accuracy": 2, "precision": 1, "recall": 1, "f1": 1,
        "rmse": 3, "mae": 1, "mape": 1, "r2": 3,
        "inference_ms": 0, "compute_cost": 1,
        "overfit_gap": 4, "robustness_drop": 4, "outlier_ratio": 3, "data_needed": 1,
        "interpretability": 5, "ease_of_implementation": 2,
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
