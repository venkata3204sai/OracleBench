
import pandas as pd

from dss.knowledge_base import apply_rules


def create_test_data():
    ranking = pd.DataFrame({
        "model_name": [
            "Random Forest",
            "Linear Regression",
            "XGBoost",
            "LightGBM",
        ],
        "score": [0.90, 0.88, 0.82, 0.80],
        "rank": [1, 2, 3, 4],
    }).set_index("model_name", drop=False).reset_index(drop=True)

    raw = pd.DataFrame({
        "accuracy": [0.51, 0.50, 0.49, 0.48],
        "inference_ms": [5.0, 10.0, 20.0, 15.0],
        "rmse": [0.20, 0.15, 0.18, 0.19],
    }, index=[
        "Random Forest",
        "Linear Regression",
        "XGBoost",
        "LightGBM",
    ])

    return ranking, raw


def test_rule_r1_low_accuracy():
    ranking, raw = create_test_data()
    rec = apply_rules(ranking, raw, {})

    assert "R1" in rec.rules_fired


def test_rule_r2_speed_priority():
    ranking, raw = create_test_data()

    weights = {
        "inference_ms": 5,
        "interpretability": 1,
    }

    rec = apply_rules(ranking, raw, weights)

    assert "R2" in rec.rules_fired
    assert rec.model_name == "Random Forest"


def test_rule_r3_interpretability_priority():
    ranking, raw = create_test_data()

    weights = {
        "inference_ms": 1,
        "interpretability": 5,
    }

    rec = apply_rules(ranking, raw, weights)

    assert "R3" in rec.rules_fired
    assert rec.model_name == "Linear Regression"


def test_rule_r4_high_rmse_warning():
    ranking, raw = create_test_data()

    # Make the recommended model's RMSE much higher.
    raw.loc["Random Forest", "rmse"] = 0.30

    rec = apply_rules(ranking, raw, {})

    assert "R4" in rec.rules_fired
    assert any("RMSE" in message for message in rec.messages)
