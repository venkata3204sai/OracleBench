"""Unit tests for the evaluation criteria (dss/evaluate.py). Owner: Chandra."""
import numpy as np
import pandas as pd
import pytest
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
