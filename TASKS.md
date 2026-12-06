# Tasks: who does what (one week)

Tick items off in your pull requests. Times are rough estimates. Help each other: if you finish early,
pick up a "shared" item at the bottom or review someone's pull request.

**Code freeze: end of Day 5.** After that, only bug fixes. Days 6–7 are for the report and reflections.

---

## Murli Mohan Sarika: data, features, knowledge base (~10 h)
Files: `dss/features.py`, `dss/knowledge_base.py`
- [ ] Run the pipeline once on the real data; note rows, date range, price range (for the report)
- [ ] `clean_prices`: fill missing minutes on a full 1-minute grid; count how many were filled; sanity-check candles
- [ ] `build_features`: ~8 more features (lagged returns, moving-average gaps, volatility, RSI, volume change, hour)
- [ ] Keep `pytest` green, especially `test_features_do_not_peek_into_the_future`
- [ ] `knowledge_base.py`: ~5 more rules (ideas in the file); each rule has id, condition, action, reason
- [ ] Review the expert scores (interpretability, ease of implementation) and write down why
- [ ] Report: **Data**, **Database**, **Knowledge base** sections (rule table + expert-score reasoning)

## Vivall Merugu: model base (~10 h)
Files: `dss/models.py`, `run_pipeline.py`
- [ ] Add Random Forest, XGBoost, LightGBM to `get_models()` with conservative settings
- [ ] Hyperparameter tuning: `RandomizedSearchCV` + `TimeSeriesSplit(n_splits=3)`, small `n_iter`
- [ ] Store the hyperparameters actually used in `TrainedModel.params` (they go to the ModelRuns table)
- [ ] Make sure the full pipeline still runs in under ~5 minutes
- [ ] Compare against a naive "no change" guess (predict 0%) and note it for the discussion
- [ ] Report: **Model base** section (why each model, settings, tuning, split, no-leakage measures)

## Chandra Venkata Sai Sarika: evaluation & decision method (~12 h)
Files: `dss/evaluate.py`, `dss/scoring.py`
- [ ] Criterion 10 overfit_gap
- [ ] Criterion 11 robustness_drop (noise + missing values, fixed seed)
- [ ] Criterion 12 outlier_ratio
- [ ] Criterion 13 data_needed (learning curve)
- [ ] Criterion 15 compute_cost (time + memory; decide and explain how they combine)
- [ ] Remove each finished one from `PLACEHOLDER_CRITERIA`
- [ ] `rank_models`: real weighted sum using the user's weights
- [ ] Tune the 3 `PROFILES` and justify them
- [ ] (if time) sensitivity check: how much a weight must change before the winner changes
- [ ] Report: **Criteria** (table: criterion, how measured, unit, better = higher/lower), **Decision method**, **Results**

## Sai Dheeraj Reddy Yerragundu: dashboard & report lead (~10 h + report)
Files: `dss/app.py`, `report/`
- [ ] Weight sliders per criterion (grouped, start from the chosen profile)
- [ ] Score bar chart, normalised heatmap, radar chart of the top models
- [ ] Predicted vs actual price chart for the recommended model
- [ ] "How does this work?" explainer in the app
- [ ] Screenshots of every part once the real results are in (Day 5)
- [ ] Report: **Introduction**, **DSS goal**, **Architecture** (diagram), **User interface**, **Conclusion**; put the whole report together

---

## Shared
- [ ] Day 1: everyone clones, installs, runs `python run_pipeline.py`, `streamlit run dss/app.py` and `pytest`
- [ ] Day 5: run everything from a fresh clone on a second laptop; freeze the code
- [ ] Day 6: **Discussion & limitations** together (e.g. direction accuracy near 50% is expected for 15-minute crypto: say so honestly)
- [ ] Day 6: one person proofreads the whole report; fix the course code (proposal says DV2573, slides say DV2643)
- [ ] Day 7: each person writes their **individual reflection** (what you built, a problem you solved, what you'd do differently)
- [ ] Day 7: zip code + report and submit
