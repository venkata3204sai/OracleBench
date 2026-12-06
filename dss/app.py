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
