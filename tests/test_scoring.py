"""Unit tests for the decision method (dss/scoring.py). Owner: Chandra."""
import pandas as pd
import pytest

from dss.evaluate import CRITERIA_KEYS
from dss.scoring import PROFILES, rank_models


def _long(wide: dict[str, dict[str, float]]) -> pd.DataFrame:
    """{model: {criterion: value}} -> long format, like the EvaluationResults table."""
    return pd.DataFrame(
        [{"model_name": m, "criterion": c, "value": v} for m, crit in wide.items() for c, v in crit.items()]
    )


# A is more accurate, B is faster (lower inference time is better).
RESULTS = _long({
    "A": {"accuracy": 0.60, "inference_ms": 10.0},
    "B": {"accuracy": 0.50, "inference_ms": 1.0},
})


def test_weights_change_the_winner():
    assert rank_models(RESULTS, {"accuracy": 5, "inference_ms": 1}).iloc[0]["model_name"] == "A"
    assert rank_models(RESULTS, {"accuracy": 1, "inference_ms": 5}).iloc[0]["model_name"] == "B"


def test_score_is_weighted_average_of_normalised_values():
    # Normalised: A = (accuracy 1, speed 0), B = (accuracy 0, speed 1).
    ranking = rank_models(RESULTS, {"accuracy": 3, "inference_ms": 1}).set_index("model_name")
    assert ranking.loc["A", "score"] == pytest.approx(3 / 4)
    assert ranking.loc["B", "score"] == pytest.approx(1 / 4)


def test_zero_weight_ignores_criterion():
    ranking = rank_models(RESULTS, {"accuracy": 0, "inference_ms": 2}).set_index("model_name")
    assert ranking.loc["B", "score"] == pytest.approx(1.0)
    assert ranking.loc["A", "score"] == pytest.approx(0.0)


def test_all_zero_weights_fall_back_to_equal_weights():
    ranking = rank_models(RESULTS, {"accuracy": 0, "inference_ms": 0})
    assert ranking["score"].tolist() == pytest.approx([0.5, 0.5])


@pytest.mark.parametrize("profile", list(PROFILES))
def test_profiles_use_real_criteria_and_valid_weights(profile):
    # A typo such as "acuracy" would be silently ignored by rank_models, so catch it here.
    for criterion, weight in PROFILES[profile].items():
        assert criterion in CRITERIA_KEYS, f"{profile}: unknown criterion {criterion!r}"
        assert 0 <= weight <= 5, f"{profile}: weight {weight} for {criterion} is outside 0..5"


def test_missing_weight_uses_default():
    # inference_ms not given -> DEFAULT_WEIGHT (1), so it ties with accuracy weight 1.
    ranking = rank_models(RESULTS, {"accuracy": 1})
    assert ranking["score"].tolist() == pytest.approx([0.5, 0.5])
