
"""Knowledge base: expert scores + if-then rules that adjust/explain recommendations.

OWNER: Murli Mohan Sarika

Expert scores:
    1 = worst, 5 = best.

Rules:
    R1: Warn when direction accuracy is low.
    R2: Consider inference speed when the user strongly prioritises it.
    R3: Consider interpretability when the user strongly prioritises it.
    R4: Warn when the recommended model has much higher RMSE.

Placeholder criteria are not used to make decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


# Expert judgement (1 = worst, 5 = best).
EXPERT_SCORES = {
    "Linear Regression": {
        "interpretability": 5,
        "ease_of_implementation": 5,
    },
    "Random Forest": {
        "interpretability": 3,
        "ease_of_implementation": 4,
    },
    "XGBoost": {
        "interpretability": 2,
        "ease_of_implementation": 3,
    },
    "LightGBM": {
        "interpretability": 2,
        "ease_of_implementation": 3,
    },
}


@dataclass
class Recommendation:
    model_name: str
    messages: list[str] = field(default_factory=list)
    rules_fired: list[str] = field(default_factory=list)


def apply_rules(
    ranking: pd.DataFrame,
    raw: pd.DataFrame,
    weights: dict[str, float],
) -> Recommendation:
    """Apply expert rules to the initial model ranking."""

    # Start with the highest-ranked model.
    rec = Recommendation(
        model_name=ranking.iloc[0]["model_name"]
    )

    rec.messages.append(
        f"{rec.model_name} has the highest weighted score for your priorities."
    )

    # Get the user's priorities.
    speed_weight = weights.get("inference_ms", 1)
    interpretability_weight = weights.get("interpretability", 1)

    # R1: Low direction accuracy.
    if "accuracy" in raw.columns and raw["accuracy"].max() < 0.52:
        rec.rules_fired.append("R1")
        rec.messages.append(
            "Warning: no model predicts the up/down direction clearly "
            "better than a coin flip (52%). Use the predictions with care."
        )

    # R2: Speed priority.
    # Only compare the top two models when their ranking scores are close.
    if (
        speed_weight >= 4
        and speed_weight >= interpretability_weight
        and len(ranking) >= 2
        and "inference_ms" in raw.columns
    ):
        first = ranking.iloc[0]
        second = ranking.iloc[1]

        score_difference = float(first["score"] - second["score"])

        if 0 <= score_difference <= 0.03:
            top_two = [first["model_name"], second["model_name"]]
            fastest_model = raw.loc[top_two, "inference_ms"].idxmin()

            rec.rules_fired.append("R2")

            if fastest_model != rec.model_name:
                rec.model_name = fastest_model
                rec.messages.append(
                    f"Speed priority: {fastest_model} is faster than the "
                    "original top-ranked model, and their ranking scores "
                    "are within 0.03."
                )
            else:
                rec.messages.append(
                    "Speed priority: the top-ranked model is also the "
                    "faster of the two closely ranked models."
                )

    # R3: Interpretability priority.
    # Linear Regression is considered when it is close to the top score.
    if (
        interpretability_weight >= 4
        and interpretability_weight > speed_weight
        and "Linear Regression" in ranking["model_name"].values
    ):
        linear_row = ranking[
            ranking["model_name"] == "Linear Regression"
        ].iloc[0]

        best_score = float(ranking.iloc[0]["score"])
        linear_score = float(linear_row["score"])

        if best_score - linear_score <= 0.05:
            rec.rules_fired.append("R3")

            if rec.model_name != "Linear Regression":
                rec.model_name = "Linear Regression"
                rec.messages.append(
                    "Interpretability priority: Linear Regression is "
                    "within 0.05 of the highest ranking score and is "
                    "easier to interpret."
                )
            else:
                rec.messages.append(
                    "Interpretability priority: Linear Regression is "
                    "already the recommended model."
                )

    # R4: Large difference in prediction error.
    # Lower RMSE is better.
    if (
        "rmse" in raw.columns
        and rec.model_name in raw.index
    ):
        best_rmse = float(raw["rmse"].min())
        recommended_rmse = float(raw.loc[rec.model_name, "rmse"])

        if best_rmse > 0 and recommended_rmse > best_rmse * 1.20:
            rec.rules_fired.append("R4")
            rec.messages.append(
                f"Warning: {rec.model_name} has more than 20% higher "
                "RMSE than the model with the lowest RMSE. "
                "Consider this prediction error when choosing a model."
            )

    return rec
