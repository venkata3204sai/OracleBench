# Report sections: Chandra (draft)

Sections 8, 9 and 11 of `OUTLINE.md`. Filled in step by step as each part of the code is finished.

---

## 8. Evaluation criteria

*Full table of all 16 criteria to be completed once criteria 11–13 and 15 are implemented. Notes per
criterion so far:*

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
compensatory: a weakness on one criterion can be made up for by strength on others. This is acceptable
here, and the knowledge-base rules catch cases where one weakness should not be compensated (for example
a model that overfits heavily).

**Example.** Two criteria, accuracy with weight 3 and speed with weight 1. Model A is the most accurate
(norm 1.0) but the slowest (norm 0.0); model B is the opposite. Score A = (3·1 + 1·0) / 4 = 0.75 and
score B = (3·0 + 1·1) / 4 = 0.25, so A is recommended because the user values accuracy three times as much.

### 9.3 Profiles

*To be written: the three preset weight profiles and the reasoning behind each weight.*

### 9.4 Sensitivity analysis

*Optional, to be written if implemented.*

---

## 11. Results

*To be written once the pipeline runs with all four models and all 16 criteria.*
