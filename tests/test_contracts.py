"""Contract tests: check that every part still fits the others.

Run before every pull request:   pytest
If a test fails after your change, either fix your code or agree the new contract with the group
(and update the docstring at the top of your file + this test).
Uses a small synthetic price series, so it runs in seconds without the real data.
"""
import math

import numpy as np
import pandas as pd
import pytest

from dss import db
from dss.config import HORIZON_MIN, MODEL_NAMES, PRICE_COL, TARGET_COL, TIMESTAMP_COL
from dss.evaluate import CRITERIA_KEYS, evaluate_model
from dss.features import build_features, clean_prices, feature_columns
from dss.knowledge_base import EXPERT_SCORES, Recommendation, apply_rules
from dss.models import chronological_split, get_models, train_models
from dss.scoring import PROFILES, normalize, profile_weights, rank_models, to_wide


@pytest.fixture(scope="module")
def prices():
    """3,000 minutes of a fake random-walk price, same columns as the real CSV."""
    rng = np.random.default_rng(0)
    n = 3000
    close = 45000 * np.exp(np.cumsum(rng.normal(0, 0.0008, n)))
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-10-01", periods=n, freq="1min", tz="UTC"),
        "open": close, "high": close * 1.0005, "low": close * 0.9995, "close": close,
        "volume": rng.uniform(5, 50, n),
    })


@pytest.fixture(scope="module")
def features(prices):
    return build_features(clean_prices(prices))


@pytest.fixture(scope="module")
def split(features):
    return chronological_split(features)


@pytest.fixture(scope="module")
def trained(split):
    train, _ = split
    cols = feature_columns(train)
    return train_models(train[cols], train[TARGET_COL])


@pytest.fixture(scope="module")
def results_long(trained, split):
    train, test = split
    cols = feature_columns(train)
    rows = []
    for name, model in trained.items():
        scores = evaluate_model(model, train[cols], train[TARGET_COL], test[cols], test[TARGET_COL], test[PRICE_COL])
        rows += [{"model_name": name, "criterion": k, "value": v} for k, v in scores.items()]
    return pd.DataFrame(rows)


# ---- features.py (Murli) -----------------------------------------------------
def test_features_shape(features):
    assert {TIMESTAMP_COL, PRICE_COL, TARGET_COL} <= set(features.columns)
    assert len(feature_columns(features)) >= 1
    assert not features.isna().any().any(), "features/target must not contain NaN"
    assert features[TIMESTAMP_COL].is_monotonic_increasing


def test_target_is_pct_change_horizon_ahead(prices, features):
    p = clean_prices(prices).set_index(TIMESTAMP_COL)[PRICE_COL]
    row = features.iloc[100]
    future = p.loc[row[TIMESTAMP_COL] + pd.Timedelta(minutes=HORIZON_MIN)]
    assert row[TARGET_COL] == pytest.approx((future / row[PRICE_COL] - 1) * 100)


def test_features_do_not_peek_into_the_future(prices):
    """Changing prices after minute k must not change any feature at or before minute k."""
    k = 2000
    changed = prices.copy()
    changed.loc[k + 1:, ["open", "high", "low", "close"]] *= 1.10
    changed.loc[k + 1:, "volume"] *= 3
    a = build_features(clean_prices(prices)).set_index(TIMESTAMP_COL)
    b = build_features(clean_prices(changed)).set_index(TIMESTAMP_COL)
    cutoff = prices.loc[k, "timestamp"]
    cols = feature_columns(a.reset_index())
    pd.testing.assert_frame_equal(a.loc[:cutoff, cols], b.loc[:cutoff, cols])


# ---- models.py (Vivall) ------------------------------------------------------
def test_split_is_chronological(split):
    train, test = split
    assert train[TIMESTAMP_COL].max() < test[TIMESTAMP_COL].min()
    gap = test[TIMESTAMP_COL].min() - train[TIMESTAMP_COL].max()
    assert gap >= pd.Timedelta(minutes=HORIZON_MIN), "train targets would overlap the test period"


def test_models_have_known_names(trained):
    assert set(get_models()) <= set(MODEL_NAMES)
    for name, model in trained.items():
        assert model.name == name
        assert hasattr(model.estimator, "predict")
        assert model.train_time_s >= 0
        assert isinstance(model.params, dict)


# ---- evaluate.py + scoring.py (Chandra) --------------------------------------
def test_evaluate_returns_all_16_criteria(results_long):
    assert len(CRITERIA_KEYS) == 16
    for name, group in results_long.groupby("model_name"):
        assert set(group["criterion"]) == set(CRITERIA_KEYS), name
        assert all(math.isfinite(v) for v in group["value"]), name


def test_normalize_is_0_to_1_and_best_is_1(results_long):
    norm = normalize(to_wide(results_long))
    assert ((norm >= 0) & (norm <= 1)).all().all()
    example = pd.DataFrame({"rmse": [0.1, 0.2], "accuracy": [0.5, 0.6]}, index=["A", "B"])
    n = normalize(example)
    assert n.loc["A", "rmse"] == 1 and n.loc["B", "accuracy"] == 1


@pytest.mark.parametrize("profile", list(PROFILES))
def test_ranking(results_long, profile):
    ranking = rank_models(results_long, profile_weights(profile))
    assert list(ranking.columns[:3]) == ["model_name", "score", "rank"]
    assert sorted(ranking["model_name"]) == sorted(results_long["model_name"].unique())
    assert ranking["score"].between(0, 1).all()
    assert ranking["score"].is_monotonic_decreasing
    assert list(ranking["rank"]) == list(range(1, len(ranking) + 1))


# ---- knowledge_base.py (Murli) -----------------------------------------------
def test_expert_scores_cover_all_models():
    for name in MODEL_NAMES:
        for key in ("interpretability", "ease_of_implementation"):
            assert 1 <= EXPERT_SCORES[name][key] <= 5


@pytest.mark.parametrize("profile", list(PROFILES))
def test_rules_return_valid_recommendation(results_long, profile):
    weights = profile_weights(profile)
    ranking = rank_models(results_long, weights)
    rec = apply_rules(ranking, to_wide(results_long), weights)
    assert isinstance(rec, Recommendation)
    assert rec.model_name in set(results_long["model_name"])
    assert rec.messages and all(isinstance(m, str) for m in rec.messages)


def test_sample_results_work_with_scoring_and_rules():
    """The app's fallback file must stay valid (Dheeraj builds the UI on it)."""
    from dss.config import SAMPLE_RESULTS_CSV
    sample = pd.read_csv(SAMPLE_RESULTS_CSV)
    assert set(sample["criterion"]) == set(CRITERIA_KEYS)
    weights = profile_weights("Balanced")
    apply_rules(rank_models(sample, weights), to_wide(sample), weights)


# ---- db.py -------------------------------------------------------------------
def test_db_round_trip(tmp_path, prices, features, results_long):
    path = tmp_path / "test.sqlite"
    db.init_db(path)
    db.save_prices(prices, db_path=path)
    assert len(db.load_prices(path)) == len(prices)
    db.save_features(features, db_path=path)
    assert list(db.load_features(path).columns) == list(features.columns)
    run_id = db.save_model_run("Linear Regression", {"a": 1}, 0.5, 100, db_path=path)
    db.replace_evaluation(results_long.assign(run_id=run_id), db_path=path)
    assert len(db.load_evaluation(path)) == len(results_long)
    path.unlink()  # fails on Windows if any helper left a connection open
