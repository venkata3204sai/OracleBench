"""Streamlit dashboard: the user interface of the DSS.

OWNER: Sai Dheeraj Reddy Yerragundu
STATUS: STUB. Shows the profile picker, recommendation and tables. Charts and sliders are TODO.

Run:  streamlit run dss/app.py
Reads results from the SQLite database (made by run_pipeline.py). If the pipeline hasn't been run yet,
it shows data/sample_results.csv (FAKE numbers) so the UI can be built in parallel.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets `streamlit run dss/app.py` import dss

import pandas as pd
import streamlit as st


import plotly.express as px
import plotly.graph_objects as go

from dss import db
from dss.config import SAMPLE_RESULTS_CSV
from dss.evaluate import CRITERIA_LABELS, PLACEHOLDER_CRITERIA
from dss.knowledge_base import apply_rules
from dss.scoring import PROFILES, profile_weights, rank_models, to_wide

st.set_page_config(page_title="OracleBench", layout="wide")
st.title("OracleBench")
st.caption("Which model should I use to predict Bitcoin 15 minutes ahead?")


def load_results() -> tuple[pd.DataFrame, bool]:
    # Not cached on purpose: 64 rows load instantly, and the page always shows the latest pipeline run.
    results = db.load_evaluation()
    if results.empty:
        return pd.read_csv(SAMPLE_RESULTS_CSV), True
    return results, False


results, is_sample = load_results()
if is_sample:
    st.warning("Showing SAMPLE (fake) results. Run `python run_pipeline.py` to compute real ones.")
elif PLACEHOLDER_CRITERIA:
    st.info(f"Not measured yet (placeholder values): {', '.join(sorted(PLACEHOLDER_CRITERIA))}")

# ---- Sidebar: what does the user care about? -----------------------------
st.sidebar.header("Your priorities")
profile = st.sidebar.radio("Profile", list(PROFILES))
weights = profile_weights(profile)
# TODO (Dheeraj): one slider (0-5) per criterion, starting at the profile's weight, e.g.
#   for key, label in CRITERIA_LABELS.items():
#       weights[key] = st.sidebar.slider(label, 0.0, 5.0, float(weights[key]), 0.5, key=f"{profile}-{key}")
#   Group them (accuracy / errors / speed & cost / trust) with st.sidebar.expander to keep it tidy.

CRITERIA_GROUPS = {
    "Accuracy": ["accuracy", "precision", "recall", "f1"],
    "Errors": ["rmse", "mae", "mape", "r2"],
    "Speed & Cost": ["inference_ms", "data_needed", "compute_cost"],
    "Trust": [
        "overfit_gap",
        "robustness_drop",
        "outlier_ratio",
        "interpretability",
        "ease_of_implementation"
    ]
}

for group, criteria in CRITERIA_GROUPS.items():

    with st.sidebar.expander(group, expanded=True):

        for key in criteria:

            label = CRITERIA_LABELS[key]

            weights[key] = st.slider(
                label,
                min_value=0.0,
                max_value=5.0,
                value=float(weights[key]),
                step=0.5,
                key=f"{profile}-{key}"
            )

# ---- Decision ------------------------------------------------------------
raw = to_wide(results)
ranking = rank_models(results, weights)
rec = apply_rules(ranking, raw, weights)

st.subheader(f"Recommended model: {rec.model_name}")
for message in rec.messages:
    st.write("- " + message)
if rec.rules_fired:
    st.caption("Rules applied: " + ", ".join(rec.rules_fired))

col1, col2 = st.columns([1, 2])
with col1:
    st.markdown("**Ranking**")
    st.dataframe(ranking, hide_index=True)


# ---- Weighted score bar chart ----

st.subheader("Model score comparison")

chart_data = ranking.copy()

chart_data["Model type"] = chart_data["model_name"].apply(
    lambda name: "Recommended" if name == rec.model_name else "Other models"
)

fig = px.bar(
    chart_data,
    x="model_name",
    y="score",
    color="Model type",
    color_discrete_map={
        "Recommended": "#BB3C0D",
        "Other models": "#9CA3AF"
    },
    
    text="score",
    title="Weighted scores of ML models",
    hover_data=["rank"]
)

fig.update_layout(
    xaxis_title="Machine Learning Models",
    yaxis_title="Weighted Score",
    yaxis_range=[0, 1],
    showlegend=True
)

fig.update_traces(
    texttemplate="%{text:.3f}",
    textposition="outside"
)

st.plotly_chart(fig, width="stretch")





# ---- Normalized heatmap ----
from dss.scoring import (
    PROFILES,
    profile_weights,
    rank_models,
    to_wide,
    normalize
)

st.subheader("Model performance across criteria")

normalized = normalize(raw)

fig_heatmap = px.imshow(
    normalized,
    text_auto=".2f",
    aspect="auto",
    color_continuous_scale="RdYlGn",
    zmin=0,
    zmax=1,
    labels={
        "x": "Evaluation Criteria",
        "y": "Machine Learning Models",
        "color": "Normalized Score"
    },
    title="Normalized Model Performance"
)

st.plotly_chart(fig_heatmap, width='stretch')


# ---- Radar chart: top 3 models ----

st.subheader("Top models comparison")

# Select the top 3 models from the ranking
top_models = ranking["model_name"].head(3).tolist()

# Create an empty radar chart
fig_radar = go.Figure()

# Get the human-readable criterion names
criteria_names = [
    CRITERIA_LABELS[key]
    for key in normalized.columns
]

# Add one radar trace for each model
for model in top_models:

    fig_radar.add_trace(
        go.Scatterpolar(
            r=normalized.loc[model].tolist(),
            theta=criteria_names,
            fill="toself",
            name=model
        )
    )

# Configure the radar chart
fig_radar.update_layout(
    title="Normalized performance of top 3 models",
    polar=dict(
        radialaxis=dict(
            visible=True,
            range=[0, 1]
        )
    ),
    showlegend=True
)

# Display in Streamlit
st.plotly_chart(fig_radar, width='stretch')

# ---- Predicted vs Actual Price Chart ----

st.subheader("Predicted vs Actual Bitcoin Price")

# Load prediction records from SQLite
preds = db.load_predictions()

if preds.empty:
    st.warning("No prediction data available. Run the pipeline first.")

else:
    # Select predictions belonging to the recommended model
    model_preds = preds[
        preds["model_name"] == rec.model_name
    ].copy()

    if model_preds.empty:
        st.warning(
            f"No predictions found for {rec.model_name}."
        )

    else:
        # Keep the last 24 hours of available test predictions
        last_timestamp = model_preds["timestamp"].max()

        cutoff = last_timestamp - pd.Timedelta(hours=24)

        model_preds = model_preds[
            model_preds["timestamp"] >= cutoff
        ].copy()

        # Reconstruct actual and predicted Bitcoin prices
        model_preds["actual_price"] = (
            model_preds["close"] *
            (1 + model_preds["actual"] / 100)
        )

        model_preds["predicted_price"] = (
            model_preds["close"] *
            (1 + model_preds["predicted"] / 100)
        )

        # Create the line chart
        fig_price = px.line(
            model_preds,
            x="timestamp",
            y=["actual_price", "predicted_price"],
            labels={
                "timestamp": "Time",
                "value": "Bitcoin Price",
                "variable": "Price Type"
            },
            title=f"Actual vs Predicted Price - {rec.model_name}"
        )

        fig_price.update_layout(
            hovermode="x unified",
            legend_title="Price Type"
        )

        st.plotly_chart(
            fig_price,
            width='stretch'
        )

# ---- How does this work? ----

st.subheader("How does this work?")

with st.expander("Understand how OracleBench makes recommendations"):

    st.markdown("""
    ### 1. Model evaluation

    OracleBench evaluates machine learning models using
    16 different criteria.

    These criteria measure prediction quality, errors,
    speed, computational cost, reliability and interpretability.

    ### 2. Normalization

    The evaluation results use different measurement scales.

    OracleBench normalizes the criteria to a common scale
    between 0 and 1.

    A score closer to 1 represents better performance,
    while a score closer to 0 represents worse performance.

    ### 3. User preferences and weights

    Users can select a predefined profile or customize
    the importance of individual criteria using sliders.

    Higher weights indicate greater importance.

    ### 4. Model ranking

    The system combines the normalized evaluation results
    with the selected weights to calculate model scores
    and rank the models.

    ### 5. Recommendation rules

    The knowledge base applies additional decision rules
    using the model ranking and evaluation results.

    The final recommendation is displayed at the top
    of the dashboard.

    ### 6. Predicted vs actual prices

    OracleBench also compares the recommended model's
    predicted Bitcoin prices with actual prices over
    the available test period.
    """)


with col2:
    st.markdown("**Raw values on the 16 criteria**")
    st.dataframe(raw.rename(columns=CRITERIA_LABELS).T)



# TODO (Dheeraj):
#   1. Bar chart of the weighted scores (plotly.express.bar), recommended model highlighted.
#   2. Heatmap of normalize(raw) (scoring.normalize): models x criteria, 0..1, so strengths/weaknesses jump out.
#   3. Radar chart of the top 2-3 models on the normalised criteria (plotly.graph_objects.Scatterpolar).
#   4. Predicted vs actual price for the recommended model over the last ~day of the test set:
#        preds = db.load_predictions(); rebuild prices with close * (1 + value / 100)
#   5. A short "How does this work?" expander explaining criteria, weights and rules in plain words.
#   Take screenshots of each part for the report once the real results are in.
