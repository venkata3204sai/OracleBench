"""Knowledge base: expert scores + if-then rules that adjust/explain the recommendation.

OWNER: Murli Mohan Sarika
STATUS: STUB. The rule mechanism works; only 1 rule is written. Expert scores are first guesses.

CONTRACT (tests/test_contracts.py checks it):
    EXPERT_SCORES[model][criterion] -> 1..5 for "interpretability" and "ease_of_implementation"
    apply_rules(ranking, raw, weights) -> Recommendation
        ranking: DataFrame [model_name, score, rank] sorted best first (from scoring.rank_models)
        raw:     DataFrame index=model_name, columns=criterion keys, raw (un-normalised) values
        weights: dict {criterion key: weight 0..5} chosen by the user
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

# Expert judgement (1 = worst, 5 = best). Write the reasoning for each number in the report.
# TODO (Murli): review these numbers and justify each in the report (cite a source where possible).
EXPERT_SCORES = {
    "Linear Regression": {"interpretability": 5, "ease_of_implementation": 5},
    "Random Forest": {"interpretability": 3, "ease_of_implementation": 4},
    "XGBoost": {"interpretability": 2, "ease_of_implementation": 3},
    "LightGBM": {"interpretability": 2, "ease_of_implementation": 3},
}


@dataclass
class Recommendation:
    model_name: str                                   # the model the DSS recommends
    messages: list[str] = field(default_factory=list)  # plain-language explanations shown in the app
    rules_fired: list[str] = field(default_factory=list)  # ids of the rules that applied, e.g. ["R1"]


def apply_rules(ranking: pd.DataFrame, raw: pd.DataFrame, weights: dict[str, float]) -> Recommendation:
    rec = Recommendation(model_name=ranking.iloc[0]["model_name"])
    rec.messages.append(f"{rec.model_name} has the highest weighted score for your priorities.")

    # R1: if no model beats a coin flip on direction, say so honestly.
    if "accuracy" in raw.columns and raw["accuracy"].max() < 0.52:
        rec.rules_fired.append("R1")
        rec.messages.append(
            "Warning: no model predicts the up/down direction clearly better than a coin flip (52%). "
            "Use the predictions with care."
        )

    # TODO (Murli): add ~5 more rules. Ideas:
    #   R2 speed: top two scores within 3% AND weights["inference_ms"] >= 4 -> recommend the faster of the two
    #   R3 overfitting: recommended model's overfit_gap is much bigger than the others -> warn, maybe pick the runner-up
    #   R4 interpretability: user weights interpretability >= 4 and Linear Regression is within 5% of the top -> pick it
    #   R5 robustness: recommended model loses a lot of accuracy on noisy data -> warn
    #   R6 data: recommended model needs much more training data than the runner-up -> mention it
    # Each rule: check a condition, append its id to rec.rules_fired, add a message, and maybe change rec.model_name.
    # Put the full rule list (id, condition, action, reason) in the report as a table.
    return rec
