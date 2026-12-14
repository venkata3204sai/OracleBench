# Report sections: Dheeraj (draft)

Sections 1, 2, 3, 10 and 13 of `OUTLINE.md`. Screenshots go in `report/figures/`.

---

## 1. Introduction & problem

Bitcoin is one of the most volatile traded assets: its price can move by several percent within an hour.
Traders and analysts therefore try to predict short-term price movements, and machine learning is a
common tool for this. There are many possible models, from a simple linear regression to gradient-boosted
tree ensembles such as XGBoost and LightGBM.

Choosing between these models is not straightforward. There is no single "best" model: one model may
predict the direction of the price slightly more often, another may make smaller errors, a third may be
faster, cheaper to train or easier to explain. Which of these properties matters most depends on the
user. A day trader acting on up/down signals needs different things from an analyst who has to explain
and defend a model to a manager. Comparing models also takes expertise: the results come as many numbers
in different units, and small differences can look important when they are not.

This makes model selection a semi-structured decision problem: the data about each model can be measured
objectively, but the final choice depends on the user's priorities and on expert judgement. Such problems
are the typical use case of a decision support system (DSS), which combines data, models and knowledge to
support, not replace, the human decision maker.

## 2. DSS goal

The goal of OracleBench is to turn the question *"Which machine learning model should I use to predict
Bitcoin 15 minutes ahead?"* into a structured, transparent, criteria-based decision.

Specifically, the system:

1. trains four candidate models (Linear Regression, Random Forest, XGBoost and LightGBM) on the same
   1-minute BTC/USDT data;
2. measures each model on 16 criteria covering prediction quality, speed and cost, reliability and
   practical use;
3. lets the user express their priorities as weights, either by choosing a preset profile (Balanced, Day
   trader or Analyst) or by setting each weight with a slider;
4. ranks the models with a weighted sum of the normalised criteria;
5. applies if-then rules from a knowledge base that warn about weak results and adjust the recommendation
   when the user has a strong priority;
6. presents one recommended model with plain-language reasons, together with charts and the raw values,
   so the user can check the recommendation instead of having to trust it blindly.

The 15-minute horizon was chosen because it is short enough to be useful for intraday trading and long
enough that a prediction can still be acted on.

## 3. Architecture

OracleBench follows the classic structure of a DSS: a data management part (database), a model management
part (model base and evaluation), a knowledge part (knowledge base) and a user interface.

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

*Figure 1: Architecture of OracleBench.*

- **Data management** (section 4–5): downloads the price data, cleans it, calculates the features and
  stores raw data, features, model runs, results and predictions in a SQLite database.
- **Model base** (section 6): the four candidate models, tuned with time-series cross-validation and
  trained on the oldest 80% of the data.
- **Evaluation engine** (section 8): measures every model on the 16 criteria using the newest 20% of the
  data, which the models have never seen.
- **Decision method** (section 9): normalises the criteria and combines them with the user's weights into
  one score per model.
- **Knowledge base** (section 7): provides the expert scores for interpretability and ease of
  implementation, and the rules that check and explain the recommendation.
- **User interface** (section 10): a web dashboard where the user sets priorities and sees the result.

The system is split into two parts that run at different times. The back end (`run_pipeline.py`) runs
once: it goes from raw data to stored results in about two minutes. The front end (`dss/app.py`) only
reads the stored results. Because ranking and rules are cheap, the dashboard re-ranks the models instantly
whenever the user changes a weight, without retraining anything.

The system is written in Python, using pandas for data handling, scikit-learn, XGBoost and LightGBM for the
models, SQLite for storage, Streamlit for the dashboard and Plotly for the charts.

## 10. User interface

The user interface is a Streamlit web dashboard, started with `streamlit run dss/app.py`. It is designed
for users who are not machine learning experts: the recommendation and its reasons come first, and the
detailed numbers follow for users who want to check them.

**Sidebar: the user's priorities.** The user first chooses a profile: Balanced, Day trader or Analyst.
The profile sets the starting position of 16 sliders, one per criterion, with weights from 0 (ignore) to
5 (very important). The sliders are grouped into Accuracy, Errors, Speed & Cost and Trust, so the user
can quickly find the criteria that matter to them. Every change re-ranks the models immediately.

*Figure 2: Sidebar with profile choice and grouped weight sliders.*

**Recommendation.** At the top of the page the dashboard shows the recommended model, followed by the
messages from the knowledge base: why this model was chosen and any warnings. With the real results, the
user sees for example that no model predicts the direction clearly better than a coin flip (rule R1).

*Figure 3: Recommendation with knowledge-base messages.*

**Ranking and raw values.** A table shows the ranking with the score of every model, next to the raw
values of all 16 criteria. The raw values are always shown because normalisation can make small
differences look large; with the raw numbers, the user can judge whether a difference really matters.

**Weighted score chart.** A bar chart shows the weighted score of each model, with the recommended model
highlighted in a different colour, so the size of the lead is visible at a glance.

*Figure 4: Weighted scores, recommended model highlighted.*

**Heatmap.** A heatmap shows the normalised value of every model on every criterion, from red (worst of
the four) to green (best of the four). It shows the strengths and weaknesses of each model in one view,
for example that Random Forest is weakest on cost and speed while LightGBM is strongest on big moves.

*Figure 5: Normalised performance heatmap.*

**Radar chart.** A radar chart compares the top three models on all criteria. Each model is one shape, so
the user can see where the models overlap and where one is clearly better.

*Figure 6: Radar chart of the top three models.*

**Predicted vs actual price.** A line chart shows the actual Bitcoin price and the price predicted by the
recommended model over the last 24 hours of the test period. The model predicts the % change; the
dashboard converts it back to a price, because a price is easier for the user to understand.

*Figure 7: Predicted vs actual price of the recommended model.*

**"How does this work?"** An expandable section explains in plain language how the system works: the
evaluation, the normalisation, the weights, the ranking and the rules. It is meant for first-time users
who want to understand the recommendation before relying on it.

If the pipeline has not been run yet, the dashboard shows demo results with a clear warning, so the
interface can be explored right away.

## 13. Conclusion & future work

OracleBench shows how a decision support system can structure the choice of a machine learning model for
Bitcoin price prediction. Instead of comparing models on one accuracy number, it measures four models on
16 criteria, lets the user state what matters to them, ranks the models with a transparent weighted sum
and explains the result with rules from a knowledge base.

On two months of 1-minute data, Linear Regression is recommended for all three user profiles: it is the
best model on 11 of the 16 criteria, and it is also the cheapest, fastest and most interpretable. The more
complex tree models bring no measurable gain in prediction quality while costing much more to train. At
the same time, no model predicts 15-minute Bitcoin moves clearly better than a naive "no change" guess.
The system reports this honestly instead of hiding it, which is an important property of a DSS: it should
help the user make a well-informed decision, and sometimes the best-informed decision is that none of the
options is good enough to rely on.

Future work could extend the system in several directions:

- **Sensitivity analysis:** show how far a weight must change before the recommended model changes, so
  the user can see how stable the recommendation is.
- **More data:** more cryptocurrencies, longer periods and other prediction horizons, to test whether the
  results hold beyond one coin and two months.
- **Better features:** order-book data or market sentiment may carry more information than past prices
  alone.
- **More models:** for example recurrent or other neural networks designed for time series.
- **User study:** validate the preset profiles and the expert scores with real traders and analysts.
