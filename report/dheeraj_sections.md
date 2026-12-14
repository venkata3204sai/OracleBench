# Report sections: Dheeraj (draft)

Sections 1, 2, 3, 10 and 13 of `OUTLINE.md`. The bullet points under "Facts" are notes to turn into
prose, then delete. Put screenshots in `report/figures/`.

---

## 1. Introduction & problem

*To write: volatile prices, many possible ML models, no single best one, why a DSS helps.*

Facts:
- Bitcoin moves a lot minute to minute; traders and analysts use ML models to predict short-term moves.
- Choosing a model is itself a decision with trade-offs: accuracy, error size, speed, cost,
  reliability, interpretability. The best model depends on who is asking.

## 2. DSS goal

*To write: turn "which model should I use?" into a structured, criteria-based decision.*

Facts:
- Question the DSS answers: which of four models (Linear Regression, Random Forest, XGBoost, LightGBM)
  should I use to predict Bitcoin 15 minutes ahead, given my priorities?
- Users: a day trader (cares about direction and big moves) and an analyst (cares about trust and
  explainability), plus a balanced default.
- Output: a ranked list, one recommended model, and plain-language reasons and warnings.

## 3. Architecture

*To write: the diagram and one short paragraph per component.*

```
Binance archive ─► Data + cleaning ─► Database (SQLite) ─► Model base (4 models)
                                                           │
                                                           ▼
                        Evaluation engine (16 criteria) ─► Decision method (weighted sum)
                                                           │
                          Knowledge base (expert scores + rules R1–R4)
                                                           │
                                                           ▼
                                             User interface (Streamlit)
```

Facts:
- Back end: `run_pipeline.py` runs data → features → training → evaluation → database (about 2 min).
- Front end: `dss/app.py` only reads from the database; changing weights re-ranks instantly without
  retraining.

## 10. User interface

*To write: a walkthrough with one screenshot per part.*

Parts of the dashboard, top to bottom:
1. Sidebar: profile picker (Balanced, Day trader, Analyst) and 16 weight sliders (0–5) in four groups
   (Accuracy, Errors, Speed & Cost, Trust).
2. Recommended model, with the knowledge-base messages and warnings.
3. Ranking table and raw values on the 16 criteria.
4. Bar chart of the weighted scores, recommended model highlighted.
5. Heatmap of the normalised criteria (0 = worst, 1 = best).
6. Radar chart of the top 3 models.
7. Predicted vs actual Bitcoin price for the recommended model (last 24 hours of the test set).
8. "How does this work?" section in plain language.

Screenshots to take (run `python run_pipeline.py`, then `streamlit run dss/app.py`):
- [ ] Full page, Balanced profile
- [ ] Analyst profile (shows rule R3)
- [ ] Sliders moved so the recommendation changes (e.g. speed weight 5)
- [ ] Each chart

## 13. Conclusion & future work

*To write once Results and Discussion are done.*

Facts for future work:
- Sensitivity analysis: how far a weight must move before the recommended model changes.
- More assets, longer periods, other prediction horizons.
- Order-book or sentiment features, which may carry more signal than past prices.
- A user study with real traders/analysts to validate the profiles.
