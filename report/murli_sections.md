# Report sections: Murli (draft)

Sections 4, 5 and 7 of `OUTLINE.md`.

---

## 4. Data

### 4.1 Source

The system uses 1-minute BTC/USDT spot candles from the Binance public data archive
(data.binance.vision). Binance is one of the largest cryptocurrency exchanges by trading volume, and its
archive provides complete monthly files that can be downloaded without an account or API key. This makes
the whole pipeline reproducible: anyone can download exactly the same data again with
`python run_pipeline.py --download`. The downloaded file is also stored in the repository
(`data/raw/btcusdt_1m.csv`), so the system runs without an internet connection.

Each candle has a timestamp (UTC), the open, high, low and close price of that minute, and the traded
volume.

### 4.2 Period and size

The data covers two full months, from 1 September 2026 00:00 to 31 October 2026 23:59 UTC: 87,840
one-minute candles. During this period the closing price moved between 75,064.90 and 87,348.89 USDT, a
range of about 16%, so the data contains both calm periods and larger moves.

Two months is a deliberate trade-off. It gives more than 70,000 training rows, which is enough for all
four models, while the full pipeline (training, tuning and evaluating all models) still finishes in about
two minutes.

### 4.3 Cleaning

The cleaning step (`clean_prices`) makes sure that every row is exactly one minute after the previous one,
because the target "price 15 minutes ahead" is computed by shifting the data 15 rows. If minutes were
missing, 15 rows ahead would no longer mean 15 minutes ahead. The steps are:

1. Sort by timestamp and remove duplicate timestamps (keeping the last one).
2. Remove invalid candles: any price that is zero or negative, a high below the low, or a high/low that
   does not contain the open and close price.
3. Rebuild a complete 1-minute time grid from the first to the last timestamp.
4. Fill each missing minute with a flat candle at the previous close price and a volume of 0, which is
   what a minute without any trades looks like.

The number of filled minutes and removed candles is recorded for every run. On this data both were 0: the
Binance archive was complete and contained no invalid candles. The cleaning step is still needed, because
it guarantees the one-row-per-minute structure for any other period or data source.

### 4.4 Features

From the cleaned prices, 12 features are calculated for every minute *t*. Each feature uses only data
from time *t* or earlier, so the models never see information from the future.

| Feature | Meaning |
|---|---|
| `ret_1`, `ret_5`, `ret_15`, `ret_60` | % price change over the last 1, 5, 15 and 60 minutes (momentum) |
| `ma_gap_5`, `ma_gap_15`, `ma_gap_60` | % distance of the price from its 5-, 15- and 60-minute moving average (trend) |
| `volatility_15`, `volatility_60` | Standard deviation of the 1-minute returns over the last 15 and 60 minutes (risk) |
| `rsi_14` | Relative Strength Index over 14 minutes (overbought/oversold, 0–100) |
| `volume_change` | Volume divided by the average volume of the last 60 minutes (unusual activity) |
| `hour` | Hour of the day in UTC (activity differs between Asian, European and US trading hours) |

The features cover the four kinds of information commonly used in technical analysis: momentum, trend,
volatility and trading activity. They are expressed as percentages or ratios instead of raw prices, so they
mean the same thing whether Bitcoin trades at 75,000 or 87,000 USDT.

The target is the % change of the close price 15 minutes ahead. The first 60 minutes have no value for the
60-minute features and the last 15 minutes have no target, so these rows are dropped, which leaves 87,765
rows for the models. An automated test (`test_features_do_not_peek_into_the_future`) changes future prices
and checks that no feature of an earlier minute changes, which proves that the features do not leak
future information.

---

## 5. Database

All data and results are stored in one SQLite database (`data/dss.sqlite`), created by the pipeline.
SQLite was chosen because it is a single file, needs no server and is built into Python, so every team
member and every user can run the system without installing a database.

| Table | Contents |
|---|---|
| PriceData | timestamp, open, high, low, close, volume, source |
| Features | timestamp, close, the 12 feature columns, target |
| ModelRuns | run_id, model_name, trained_at, hyperparameters (JSON), train_time_s, n_train |
| EvaluationResults | run_id, model_name, criterion, value (4 models × 16 criteria = 64 rows) |
| Predictions | timestamp, model_name, close, actual, predicted (test set, for the charts) |

The tables follow the flow of the data through the system, and each stage is kept separate:

- **Raw data is never changed.** PriceData keeps the candles as downloaded, with their source, so the
  cleaning and features can always be recalculated from the original.
- **Features are stored separately** from the raw prices, so it is clear exactly which inputs the models
  were trained on.
- **ModelRuns records every training run** with the hyperparameters found by tuning (as JSON, because each
  model has different parameters) and the training time. This makes every result traceable to the exact
  model settings that produced it.
- **EvaluationResults uses a long format**: one row per model and criterion instead of one column per
  criterion. A new criterion can therefore be added without changing the table structure.
- **Predictions** stores the test-set predictions so that the dashboard can draw the predicted vs actual
  price chart.

The dashboard only reads from the database. It never trains a model, so it loads instantly, and changing
the weights re-ranks the models without any recalculation of the criteria.

---

## 7. Knowledge base

The knowledge base adds expert knowledge that cannot be measured from the data. It has two parts: expert
scores for two of the criteria, and if-then rules that check and explain the recommendation.

### 7.1 Expert scores

Interpretability (criterion 14) and ease of implementation (criterion 16) cannot be calculated from
predictions, so they are scored by judgement on a scale from 1 (worst) to 5 (best).

| Model | Interpretability | Ease of implementation |
|---|---:|---:|
| Linear Regression | 5 | 5 |
| Random Forest | 3 | 4 |
| XGBoost | 2 | 3 |
| LightGBM | 2 | 3 |

**Interpretability** is how easily a user can understand why the model makes a prediction.

- *Linear Regression (5):* the prediction is a weighted sum of the features, and each coefficient shows
  directly how much a feature pushes the prediction up or down.
- *Random Forest (3):* the 150 trees of the tuned model cannot be read one by one, but the model is an average of simple
  decision trees and gives reliable feature importances. Its behaviour is easier to reason about than
  boosting because every tree is trained independently.
- *XGBoost and LightGBM (2):* each tree corrects the errors of all previous trees, so no single tree has a
  meaning on its own. Explaining a prediction needs extra tools such as SHAP values.

**Ease of implementation** is how much knowledge and effort it takes to train, tune and maintain the model.

- *Linear Regression (5):* no hyperparameters to tune and part of scikit-learn; it trains in a fraction of
  a second.
- *Random Forest (4):* part of scikit-learn, works well with default settings and has few important
  hyperparameters (number of trees, depth, leaf size).
- *XGBoost and LightGBM (3):* need an extra library and have many interacting hyperparameters (learning
  rate, number of trees, depth, subsampling) that must be tuned together to avoid overfitting.

The scores are a reasoned judgement and therefore subjective. They are kept in one place in the code, so
they are easy to change if a user disagrees, and the user can lower the weight of both criteria to zero.

### 7.2 Rules

After the weighted sum has ranked the models (section 9), four if-then rules check the result. A rule can
add a message for the user, change the recommended model, or both. Every message is shown in the
dashboard next to the recommendation, so the user can see why the system recommends what it does.

| ID | Condition | Action | Reason |
|---|---|---|---|
| R1 | The best direction accuracy of all models is below 0.52 | Warn that no model predicts the up/down direction clearly better than a coin flip | A recommendation should never hide that even the best model is barely better than guessing. 0.52 leaves a small margin above 50% for random variation. |
| R2 | The user weights speed at 4 or more (and at least as high as interpretability), and the top two scores are within 0.03 | Recommend the faster of the two | When two models are practically equal overall, the user's strong preference should decide. |
| R3 | The user weights interpretability at 4 or more (and higher than speed), and Linear Regression is within 0.05 of the top score | Recommend Linear Regression | A user who must explain the model gains a lot from a fully interpretable model and loses little in score. |
| R4 | The recommended model's RMSE is more than 20% higher than the lowest RMSE | Warn about the higher prediction error | The weighted sum can compensate a large error with strengths elsewhere; the user should know about it. |

R2 and R3 only apply when the user has a clear priority, and the conditions on the two weights make sure
that both rules can never fire at the same time and pull in different directions. The thresholds (0.03 and
0.05) are small compared with the 0–1 score range, so a rule can only switch between models that are
already close; it can never overturn a clear result of the weighted sum.

On the real results R1 fires for all three profiles, because the best direction accuracy is 0.514. R3
also fires for the Analyst profile, where it confirms Linear Regression, which was already ranked first.
R2 and R4 do not fire: no preset profile gives speed a weight of 4 or more, and the recommended model
already has the lowest RMSE. R2 fires when the user raises the speed slider to 4 or more and the top two
models are close.

Each rule has an automated test (`tests/test_knowledge_rules.py`) that builds a situation in which the
rule must fire and checks the result.
