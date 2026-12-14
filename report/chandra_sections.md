# Report sections: Chandra (draft)

Sections 8, 9 and 11 of `OUTLINE.md`.

---

## 8. Evaluation criteria

Each model is measured on 16 criteria in five groups: direction (1, 6–8), error size (2–5), speed and cost
(9, 15), reliability (10–13) and practical use (14, 16). All measurements use the same chronological test set (the
last 20% of the period). The target is the % change of the price 15 minutes ahead; "direction" means
whether that change is positive (up) or not.

| # | Criterion (key) | How measured | Unit | Better |
|---|---|---|---|---|
| 1 | Direction accuracy (`accuracy`) | Share of test rows where the predicted direction (up/down) is right | share 0–1 | higher |
| 2 | RMSE (`rmse`) | Root mean squared error of the predicted % change | percentage points | lower |
| 3 | MAE (`mae`) | Mean absolute error of the predicted % change | percentage points | lower |
| 4 | MAPE (`mape`) | Mean absolute % error of the predicted price (rebuilt from the % change) | % | lower |
| 5 | R² (`r2`) | Share of the variance of the % change explained by the model | – (≤ 1) | higher |
| 6 | Precision (`precision`) | Of the "up" predictions, the share that really went up | share 0–1 | higher |
| 7 | Recall (`recall`) | Of the real "up" moves, the share predicted as up | share 0–1 | higher |
| 8 | F1-score (`f1`) | Harmonic mean of precision and recall | share 0–1 | higher |
| 9 | Inference time (`inference_ms`) | Time to predict, per 1,000 rows | ms | lower |
| 10 | Overfitting risk (`overfit_gap`) | Test RMSE minus training RMSE | percentage points | lower |
| 11 | Robustness (`robustness_drop`) | Accuracy on clean test data minus accuracy on a copy with 5% noise and 5% missing values | share 0–1 | lower |
| 12 | Error on big moves (`outlier_ratio`) | MAE on the 5% largest actual moves divided by MAE on the rest | ratio | lower |
| 13 | Data needed (`data_needed`) | Smallest share of training data (0.10/0.25/0.50/1.0) reaching 95% of full accuracy | share | lower |
| 14 | Interpretability (`interpretability`) | Expert score from the knowledge base | 1–5 | higher |
| 15 | Computational cost (`compute_cost`) | Training time × peak training memory | MB·s | lower |
| 16 | Ease of implementation (`ease_of_implementation`) | Expert score from the knowledge base | 1–5 | higher |

Notes on the criteria that needed design decisions:

### 10. Overfitting risk (`overfit_gap`)

| How measured | Unit | Better |
|---|---|---|
| RMSE on the test set minus RMSE on the training set | percentage points (of the 15-minute % change) | lower |

A model that has memorised noise in the training data has a low training error but a much higher error on
new data. The gap between the two errors shows how much of the model's training performance is real. A
small gap means the model generalises; a large gap means it overfits and its training results should not
be trusted. RMSE is used because it is the main error measure of the system (criterion 2), so the gap is
in the same unit as the test error itself.

The gap can be slightly negative when the test period is calmer (easier to predict) than the training
period. This does not mean the model "underfits"; it shows that the gap also depends on market conditions
in the two periods, which is a limitation of using one chronological split.

### 11. Robustness to noisy and missing data (`robustness_drop`)

| How measured | Unit | Better |
|---|---|---|
| Direction accuracy on the clean test set minus direction accuracy on a deliberately disturbed copy | share (0–1), e.g. 0.03 = 3 percentage points | lower |

Live market data is never perfect: feeds lag, values can be slightly wrong and minutes can be missing. A
model that is useful in practice should give almost the same answers when its input is slightly
disturbed. To test this, a copy of the test features is disturbed in two ways:

1. **Noise:** every value gets random Gaussian noise with a standard deviation of 5% of that feature's own
   standard deviation, so each feature is disturbed in proportion to its usual spread.
2. **Missing values:** 5% of all values are removed at random and filled with the previous minute's value
   (forward-fill), the way a live system would handle a gap.

The model predicts on the disturbed copy, and the drop in direction accuracy compared with the clean test
set is the criterion. Direction accuracy is used because it is what a trader acts on (up or down). A fixed
random seed (42, shared by the whole project) makes the disturbance identical on every run and for every
model, so the comparison is fair and the results are reproducible. The original test data is not changed.

A drop can be slightly negative by chance (the noise happens to turn a few wrong predictions into right
ones); this means the model is robust, not that noise helps it.

### 12. Error on big moves (`outlier_ratio`)

| How measured | Unit | Better |
|---|---|---|
| MAE on the 5% of test rows with the largest actual move divided by MAE on the other 95% | ratio (no unit) | lower |

Most 15-minute Bitcoin moves are small, but a few are large (news, liquidations, sudden spikes). These are
the moments where a wrong prediction costs a trader the most. The criterion asks whether a model stays
reliable during such moves or breaks down. The "big move" rows are the 5% of the test set with the largest
absolute actual change (|y| at or above the 95th percentile). A ratio of 1 would mean the model is as
accurate on big moves as on normal ones; a ratio of 10 means its error is ten times larger when the market
moves sharply.

MAE (not RMSE) is used here because RMSE squares the errors and would exaggerate the big-move side even
more; MAE keeps the ratio easy to read ("x times larger error"). Because the outlier rows are defined by the
actual move and not by the prediction, every model is judged on exactly the same rows, so the comparison
is fair. If a model had zero error on the normal rows, a very small number replaces the zero so that the
ratio stays finite.

Note: almost every model will have a ratio well above 1, because large moves are by nature harder to
predict. What matters for the decision is how the four models compare with each other.

### 13. Share of training data needed (`data_needed`)

| How measured | Unit | Better |
|---|---|---|
| Smallest share of the training data (0.10, 0.25, 0.50 or 1.0) on which a fresh copy of the model reaches at least 95% of the full model's test direction accuracy | share of training rows | lower |

Some models learn useful patterns from a short history; others need a lot of data before they perform
well. A model that needs less data is more practical: it can be used for coins with a short trading
history and it can be retrained quickly when market behaviour changes. This is a simplified learning
curve.

A fresh, untrained copy of the model with the same settings (`sklearn.base.clone`) is trained on the
most recent 10% of the training rows and tested on the normal test set. If its direction accuracy is at
least 95% of the accuracy of the model trained on all training data, the criterion is 0.10. If not, 25% and
then 50% are tried in the same way; if none is good enough, the value is 1.0. The most recent rows are used
because recent market behaviour is closest to the test period, which is what a user with limited data
would also do. The 95% threshold accepts a small loss of accuracy in exchange for much less data;
requiring exactly equal accuracy would be too strict, because accuracy varies a little from fit to fit.

Limitation: only four sizes are tried, so the criterion is coarse (two models can both score 0.25 while one
of them actually needs 15% and the other 25%). Trying more sizes would make the pipeline slower, because
every size means one more training run per model.

### 15. Computational cost (`compute_cost`)

| How measured | Unit | Better |
|---|---|---|
| Training time × peak memory used while training | MB·s (megabyte-seconds) | lower |

Training a model uses two resources: time and memory. Both matter to a user who has to retrain models
regularly or run them on limited hardware. Time is the duration of the model's final training run
(measured by the model base). Peak memory is measured with Python's `tracemalloc` while a fresh copy of
the model (`clone`) is trained on the same training data. The time of this second run is not used,
because memory tracing slows Python down and would make the time unfair.

Time and memory have different units, so they cannot simply be added. Three ways of combining them were
considered:

1. **Product, time × memory (chosen).** This is how cloud providers bill computing (for example AWS
   Lambda charges per GB-second), so the number has a real meaning: the "amount of computer" a model
   occupies. It needs no arbitrary constants.
2. **Weighted sum with an exchange rate** (e.g. 100 MB counts as 1 second). Rejected because the exchange
   rate would be an arbitrary choice that cannot be justified.
3. **Normalising time and memory separately and averaging them.** Not possible inside the evaluation
   engine, because each model is evaluated on its own and normalising needs the values of all models.

Limitation: `tracemalloc` only sees memory allocated through Python (including NumPy and scikit-learn).
Libraries that allocate memory directly in C++ (parts of XGBoost and LightGBM) are partly invisible to it,
so their memory, and therefore their cost, may be underestimated. Measuring the memory of the whole
process would include it, but is much less precise for a short training run.

On the real data, Linear Regression scores 1.08 MB·s and Random Forest is by far the most expensive at
124 MB·s (3.3 s of training). XGBoost (1.11 MB·s) and LightGBM (2.72 MB·s) look almost as cheap as Linear
Regression, which is partly the `tracemalloc` limitation above.

---

## 9. Decision method

The DSS has to compare four models on 16 criteria that use very different units: accuracy is a share
between 0 and 1, RMSE is in percentage points, inference time is in milliseconds and the expert scores
are on a 1–5 scale. For some criteria a higher value is better (accuracy, R²), for others a lower value is
better (RMSE, inference time). The decision method turns these values into one score per model in two
steps: normalisation and a weighted sum.

### 9.1 Min-max normalisation

Every criterion is rescaled to the range 0–1 so that the criteria can be compared and added together.
For criterion *c* and model *m*:

- if a higher value is better: norm = (x − min) / (max − min)
- if a lower value is better: norm = 1 − (x − min) / (max − min)

After this step, 1 always means "best of the four models" and 0 means "worst of the four", whatever the
criterion. If all four models have exactly the same value on a criterion, it does not separate them, so
every model gets 1 on it.

A limitation is that the scale is relative. A model that is only slightly worse than the best still
receives 0 if it is the worst of the four, so small differences can look large after normalisation. The
raw values are therefore always shown next to the scores in the dashboard.

### 9.2 Weighted sum model (WSM)

The user gives each criterion a weight from 0 to 5 that expresses how important it is to them. The score
of model *m* is the weighted average of its normalised values:

score(m) = Σ_c ( w_c · norm_c(m) ) / Σ_c w_c

The models are ranked from highest to lowest score, and the model ranked first is the recommendation
(before the if-then rules of the knowledge base are applied).

Design choices:

- **Dividing by the total weight** keeps every score between 0 and 1 and makes only the ratios between
  weights matter: weights 3 and 1 give the same ranking as 6 and 2. The user does not have to think about
  the absolute size of the numbers.
- **A weight of 0** removes a criterion from the decision completely.
- **Criteria without a weight** get a default weight of 1, so they still count a little. A profile only has
  to list the criteria it cares more about.
- **If every weight is 0**, all criteria count equally instead of dividing by zero, so the dashboard never
  breaks.

The weighted sum was chosen because it is simple, transparent and easy to explain to a non-expert user:
every score can be traced back to "this model is good on criteria you said were important". It is also
compensatory: a weakness on one criterion can be made up for by strength on others. This is a known
limitation: a model that is clearly weak on one criterion can still be ranked first if it is strong on the
others. To make such weaknesses visible, the dashboard shows the raw value of every criterion next to the
ranking, so the user can check the recommended model before relying on it.

**Example.** Two criteria, accuracy with weight 3 and speed with weight 1. Model A is the most accurate
(norm 1.0) but the slowest (norm 0.0); model B is the opposite. Score A = (3·1 + 1·0) / 4 = 0.75 and
score B = (3·0 + 1·1) / 4 = 0.25, so A is recommended because the user values accuracy three times as much.

### 9.3 Profiles

Setting 16 weights by hand is a lot to ask of a user, so the DSS offers three preset profiles for typical
users. A profile only sets the starting position of the weight sliders; the user can adjust any weight
afterwards.

**Design principles.**

1. *Think in groups, not single criteria.* Several criteria measure almost the same thing. Accuracy,
   precision, recall and F1 all measure whether the up/down direction is right; RMSE, MAE, MAPE and R² all
   measure how far the predicted change is from the real one. Giving all four of a group a high weight
   would count the same property four times. Each profile therefore gives one main criterion per group a
   high weight and the related ones a lower weight. The 16 criteria are grouped as: direction (4), error
   size (4), speed + cost (2), reliability (overfit_gap, robustness_drop, outlier_ratio, data_needed) and
   practical use (interpretability, ease_of_implementation).
2. *Ask what goes wrong for this user.* For every criterion: "if a model is weak here, what does this user
   lose?" If the answer is "little or nothing", the weight is low or 0.
3. *Beware of tiny differences that normalisation makes look large.* Min-max normalisation turns the
   smallest difference between the best and the worst model into the full 0–1 range. Inference time is the
   clearest case: even the slowest model predicts 1,000 rows in well under a second, while the forecast
   looks 15 minutes ahead, so speed differences have no practical effect. A high weight on inference time
   would let a practically irrelevant difference decide the recommendation, so no profile gives it more
   than 2.

**Balanced.** For a user without strong preferences. "Balanced" is defined as *every group of criteria
gets the same share (20%)*, not every criterion. With all weights equal, the two groups with four criteria
(direction and error size) would together decide half of the score, while cost and practical use would
carry only a quarter. The criteria of the two small groups (inference_ms, compute_cost, interpretability,
ease_of_implementation) therefore get weight 2 and all others weight 1.

**Day trader (direction + big moves).** Trades several times a day on the up/down signal.

| Criterion | Weight | Reason |
|---|---|---|
| accuracy | 5 | The up/down signal is what the trader acts on. |
| precision | 4 | A wrong "up" leads to a buy that loses money; precision measures how often "up" is right. |
| f1 | 2 | Overall balance of the up signal; partly repeats accuracy and precision. |
| recall | 1 | A missed "up" is a missed chance, not a loss, so it matters less than precision. |
| mae | 2 | How far off the predicted move is affects profit size; MAE is the easiest to read. |
| rmse, r2 | 1 | Repeat the information in MAE. |
| mape | 0 | Almost identical to MAE here (the price is rebuilt from the same % change), so it would only double-count. |
| outlier_ratio | 4 | Big moves are where most money is made or lost. |
| robustness_drop | 3 | Live market feeds are noisy and sometimes miss minutes. |
| overfit_gap | 2 | A model that overfits will disappoint in live trading. |
| data_needed, compute_cost | 2 | The trader retrains often on recent data, so a model that learns from less data and trains cheaply is practical. |
| inference_ms | 1 | All models are fast enough for a 15-minute forecast (principle 3). |
| ease_of_implementation | 1 | Not a main concern. |
| interpretability | 0 | The trader judges the model by its results, not by its explanation. |

Shares per group: direction 39%, reliability 35%, error size 13%, speed + cost 10%, practical 3%.
The name was changed from "speed + direction" because, following principle 3, speed is deliberately not
a main factor.

**Analyst (trust + explainability).** Must explain and defend the chosen model to a manager or client.

| Criterion | Weight | Reason |
|---|---|---|
| interpretability | 5 | The analyst has to explain why the model predicts what it predicts. |
| overfit_gap, robustness_drop | 4 | Evidence that the results are real and not luck or memorised noise: the basis for trusting the model. |
| rmse, r2 | 3 | The standard measures of fit in reports; R² is easy to explain ("share of movement explained"). |
| outlier_ratio | 3 | The analyst must be able to say how the model behaves in market shocks. |
| accuracy | 2 | Relevant, but the analyst does not trade on single signals. |
| ease_of_implementation | 2 | The model must be easy to reproduce and maintain. |
| precision, recall, f1, mae, mape, data_needed, compute_cost | 1 | Supporting information; they repeat other criteria or are not a main concern. |
| inference_ms | 0 | The analyst does not trade live, so prediction speed does not matter. |

Shares per group: reliability 36%, error size 24%, practical 21%, direction 15%, speed + cost 3%.

**Effect.** On the real results all three profiles recommend Linear Regression, because it is the best
model on most criteria (section 11). The profiles still change the rest of the ranking: Balanced and Day
trader put LightGBM second, while Analyst puts Random Forest second because of its higher interpretability
score and small overfitting gap.

**Limitation.** The weights are a reasoned judgement, not measured user preferences. They were not
validated with real traders or analysts; a user study would be the next step. Because the user can
change every weight, the profiles are only a starting point.

---

## 11. Results

All results come from one run of `run_pipeline.py` on two months of 1-minute BTC/USDT data
(September–October 2026). The test set is the last 20% of the period: 17,553 rows, 19–31 October 2026.

### 11.1 Raw values on the 16 criteria

| # | Criterion | Better | Linear Regression | Random Forest | XGBoost | LightGBM |
|---|---|---|---:|---:|---:|---:|
| 1 | Direction accuracy | higher | **0.514** | 0.502 | 0.507 | 0.506 |
| 2 | RMSE (pp) | lower | **0.1807** | 0.1813 | 0.1822 | 0.1818 |
| 3 | MAE (pp) | lower | **0.1220** | 0.1223 | 0.1224 | 0.1225 |
| 4 | MAPE (%) | lower | **0.1221** | 0.1223 | 0.1225 | 0.1225 |
| 5 | R² | higher | **−0.002** | −0.008 | −0.018 | −0.014 |
| 6 | Precision | higher | **0.495** | 0.484 | 0.489 | 0.487 |
| 7 | Recall | higher | 0.532 | 0.557 | **0.558** | 0.551 |
| 8 | F1-score | higher | 0.513 | 0.518 | **0.521** | 0.517 |
| 9 | Inference time (ms / 1,000 rows) | lower | **0.30** | 5.83 | 1.17 | 1.44 |
| 10 | Overfitting gap (pp) | lower | **−0.0020** | 0.0007 | 0.0081 | 0.0065 |
| 11 | Robustness drop | lower | −0.0003 | 0.0001 | 0.0027 | **−0.0023** |
| 12 | Error on big moves (ratio) | lower | 5.38 | 5.37 | 5.31 | **5.29** |
| 13 | Data needed (share) | lower | 0.10 | 0.10 | 0.10 | 0.10 |
| 14 | Interpretability (1–5) | higher | **5** | 3 | 2 | 2 |
| 15 | Compute cost (MB·s) | lower | **1.08** | 123.97 | 1.11 | 2.72 |
| 16 | Ease of implementation (1–5) | higher | **5** | 4 | 3 | 3 |

Bold = best of the four. pp = percentage points of the 15-minute % change.

Linear Regression is best on 11 of the 16 criteria and tied on one (data needed). XGBoost is best on
recall and F1, and LightGBM on robustness and error on big moves.

### 11.2 Ranking per profile

| Rank | Balanced | Day trader | Analyst |
|---|---|---|---|
| 1 | Linear Regression (0.830) | Linear Regression (0.736) | Linear Regression (0.801) |
| 2 | LightGBM (0.457) | LightGBM (0.555) | Random Forest (0.457) |
| 3 | XGBoost (0.430) | XGBoost (0.490) | LightGBM (0.407) |
| 4 | Random Forest (0.385) | Random Forest (0.332) | XGBoost (0.244) |

Scores are the weighted sums of section 9.2 (0–1).

### 11.3 Rules fired

| Profile | Rules | Effect |
|---|---|---|
| Balanced | R1 | Warning: no model predicts the direction clearly better than a coin flip (52%). |
| Day trader | R1 | Same warning. |
| Analyst | R1, R3 | Same warning; R3 confirms Linear Regression for its interpretability (it was already first). |

R2 (speed) does not fire with the preset profiles, because none gives inference time a weight of 4 or
more. R4 (high RMSE) does not fire, because the recommended model has the lowest RMSE.

### 11.4 Observations

- **The recommendation is stable.** Linear Regression wins for every profile with a clear margin. The
  winner only changes when the user puts almost all weight on criteria where another model is best: for
  example, weighting only F1 or recall recommends XGBoost, and weighting only error on big moves recommends
  LightGBM. Raising F1 and recall to 5 in the Day trader profile narrows the gap (Linear Regression 0.601,
  XGBoost 0.584) but does not change the winner.
- **The differences in prediction quality are very small.** Direction accuracy ranges from 0.502 to 0.514
  and RMSE from 0.1807 to 0.1822. Min-max normalisation stretches these small differences to the full 0–1
  range (section 9.1), which is why the scores in 11.2 look further apart than the models really are.
- **No model has real predictive power.** R² is negative for all four models: each predicts the 15-minute
  change slightly worse than always predicting the average change. A naive "no change" prediction has a
  direction accuracy of 0.519 and an RMSE of 0.1806, as good as or better than every model (section 6.5).
  Rule R1 warns the user about this in the dashboard.
- **Some criteria do not separate the models.** Every model reaches 95% of its full accuracy with only 10%
  of the training data, so data needed is 0.10 for all four and gets the same normalised value. This fits
  the previous point: when accuracy is close to a coin flip, more data adds little. The overfitting gap and
  robustness drop are also tiny for all models (below 0.01), because the conservative settings of the
  model base keep the trees shallow.
- **Cost separates the models most clearly.** Random Forest needs about 115 times the compute cost of
  Linear Regression and is about 20 times slower to predict, without being more accurate.
