"""Unit tests for the evaluation criteria (dss/evaluate.py). Owner: Chandra."""
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from dss.evaluate import PLACEHOLDER_CRITERIA, evaluate_model
from dss.models import TrainedModel


@pytest.fixture(scope="module")
def memoriser_results():
    """A fully grown decision tree on pure noise: it memorises the training data (train RMSE = 0)
    and learns nothing useful, so it is the textbook example of overfitting."""
    rng = np.random.default_rng(0)
    X_train = pd.DataFrame({"x1": rng.normal(size=300), "x2": rng.normal(size=300)})
    y_train = pd.Series(rng.normal(size=300))
    X_test = pd.DataFrame({"x1": rng.normal(size=100), "x2": rng.normal(size=100)})
    y_test = pd.Series(rng.normal(size=100))
    close_test = pd.Series(np.full(100, 50_000.0))
    tree = DecisionTreeRegressor(random_state=0).fit(X_train, y_train)
    trained = TrainedModel(name="Linear Regression", estimator=tree)  # name only used for expert scores
    return evaluate_model(trained, X_train, y_train, X_test, y_test, close_test)


# ---- 10 overfit_gap ----------------------------------------------------------
def test_overfit_gap_is_measured():
    assert "overfit_gap" not in PLACEHOLDER_CRITERIA


def test_overfit_gap_is_test_rmse_minus_train_rmse(memoriser_results):
    # Train RMSE is 0 for a memoriser, so the gap equals the test RMSE.
    assert memoriser_results["overfit_gap"] > 0
    assert memoriser_results["overfit_gap"] == pytest.approx(memoriser_results["rmse"])


# ---- 12 outlier_ratio --------------------------------------------------------
def _always_zero_results(y_test: np.ndarray) -> dict[str, float]:
    """Evaluate a model that always predicts 0% change, so its error on each row is simply |y|."""
    n = len(y_test)
    X = pd.DataFrame({"x": np.arange(n, dtype=float)})
    model = DummyRegressor(strategy="constant", constant=0.0).fit(X, np.zeros(n))
    trained = TrainedModel(name="Linear Regression", estimator=model)
    return evaluate_model(trained, X, pd.Series(np.zeros(n)), X, pd.Series(y_test), pd.Series(np.full(n, 50_000.0)))


def test_outlier_ratio_is_measured():
    assert "outlier_ratio" not in PLACEHOLDER_CRITERIA


def test_outlier_ratio_compares_big_moves_to_normal_moves():
    # 95 normal minutes (move 0.1%) and 5 big moves (2%). Error = |y|, so ratio = 2.0 / 0.1 = 20.
    y = np.array([0.1, -0.1] * 47 + [0.1] + [2.0, -2.0, 2.0, -2.0, 2.0])
    assert _always_zero_results(y)["outlier_ratio"] == pytest.approx(20.0)


def test_outlier_ratio_is_finite_when_normal_error_is_zero():
    # Normal rows are predicted perfectly (y = 0 there): ratio must not become infinity.
    y = np.array([0.0] * 95 + [2.0] * 5)
    assert np.isfinite(_always_zero_results(y)["outlier_ratio"])


# ---- 11 robustness_drop ------------------------------------------------------
def _sensitive_model_inputs():
    """y = x exactly, so a linear model is perfect on clean data; noise near x = 0 flips the direction."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=500)
    X = pd.DataFrame({"x": x})
    model = LinearRegression().fit(X, x)
    trained = TrainedModel(name="Linear Regression", estimator=model)
    return trained, X, pd.Series(x), X.copy(), pd.Series(x), pd.Series(np.full(500, 50_000.0))


def test_robustness_drop_is_measured():
    assert "robustness_drop" not in PLACEHOLDER_CRITERIA


def test_robustness_drop_is_zero_for_a_model_that_ignores_its_inputs():
    y = np.array([0.1, -0.2, 0.3, -0.4] * 25)
    assert _always_zero_results(y)["robustness_drop"] == pytest.approx(0.0)


def test_robustness_drop_is_positive_for_a_model_that_relies_on_its_inputs():
    assert evaluate_model(*_sensitive_model_inputs())["robustness_drop"] > 0


def test_robustness_drop_is_repeatable():
    # Fixed random seed: the same model and data must always give the same number.
    assert evaluate_model(*_sensitive_model_inputs())["robustness_drop"] == \
        evaluate_model(*_sensitive_model_inputs())["robustness_drop"]


def test_robustness_does_not_change_the_callers_test_data():
    args = _sensitive_model_inputs()
    X_test_before = args[3].copy()
    evaluate_model(*args)
    pd.testing.assert_frame_equal(args[3], X_test_before)
