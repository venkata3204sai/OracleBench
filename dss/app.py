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
# TODO (Sai): one slider (0-5) per criterion, starting at the profile's weight, e.g.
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

with col2:
    st.markdown("**Raw values on the 16 criteria**")
    st.dataframe(raw.rename(columns=CRITERIA_LABELS).T)



# TODO (Sai):
#   1. Bar chart of the weighted scores (plotly.express.bar), recommended model highlighted.
#   2. Heatmap of normalize(raw) (scoring.normalize): models x criteria, 0..1, so strengths/weaknesses jump out.
#   3. Radar chart of the top 2-3 models on the normalised criteria (plotly.graph_objects.Scatterpolar).
#   4. Predicted vs actual price for the recommended model over the last ~day of the test set:
#        preds = db.load_predictions(); rebuild prices with close * (1 + value / 100)
#   5. A short "How does this work?" expander explaining criteria, weights and rules in plain words.
#   Take screenshots of each part for the report once the real results are in.
