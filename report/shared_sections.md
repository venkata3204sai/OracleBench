# Report sections: shared (draft)

Sections 12, 14 and 15 of `OUTLINE.md`.

---

## 12. Discussion & limitations

**Prediction quality.** The most important finding is that none of the four models predicts the
15-minute direction of Bitcoin clearly better than chance. Direction accuracy lies between 50.2% and
51.4%, R² is slightly negative for every model, and a naive "no change" prediction is as good as or
better than all of them. This is not a failure of the system but a realistic result: short-term price
movements of a heavily traded asset are close to unpredictable from past prices and volume alone, which is
in line with the efficient market hypothesis (Fama, 1970). Any model that claimed a large edge on this
task would more likely be a sign of data leakage than of real skill. The system was built to avoid
leakage (chronological split, a gap before the test period, features that only use past data, and
time-series cross-validation), and the honest result shows that these measures work. Rule R1 makes sure
the user sees this result instead of only a ranking.

**What the DSS still adds.** Even when prediction quality is weak, the DSS answers a useful question:
given that the models are almost equally (in)accurate, which one is the most sensible choice? The answer
is clear for every profile: Linear Regression, because it is as accurate as the complex models while being
faster, cheaper and easier to explain. Without the system, a user might choose a more complex model
because it is assumed to be better.

**Limitations of the data.**

- *One asset, one period, one horizon.* The results are based on BTC/USDT, two months (September–October
  2026) and a 15-minute horizon. Other coins, market phases or horizons may favour other models.
- *One chronological split.* The models are tested on a single test period of 12 days. If this period
  happened to be calmer or more turbulent than usual, some criteria (for example the overfitting gap) are
  affected. Walk-forward testing over several periods would give more reliable estimates.
- *Price and volume only.* The features only use the price and volume history. Information that may move
  prices, such as news, order-book depth or sentiment, is not included.

**Limitations of the decision method.**

- *Relative normalisation.* Min-max normalisation turns the smallest difference between the best and the
  worst model into the full 0–1 range. Very small differences in accuracy or error can therefore look
  important in the scores. The dashboard always shows the raw values to make this visible.
- *Compensation.* The weighted sum allows a weakness on one criterion to be compensated by strengths on
  others. Rule R4 partly addresses this by warning about a large error gap.
- *Subjective inputs.* The expert scores (interpretability and ease of implementation) and the weights of
  the three profiles are reasoned judgements, not measured values. They were not validated with real
  traders or analysts.
- *Criteria that do not separate the models.* On this data every model needs only 10% of the training data
  to reach 95% of its full accuracy, so the data-needed criterion gives no information. This is a
  consequence of the low prediction quality: when accuracy is close to 50%, more data adds little.
- *Memory measurement.* Compute cost uses Python's `tracemalloc`, which does not see all memory used inside
  the C++ code of XGBoost and LightGBM, so their cost may be underestimated.

## 14. References

Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.

Binance. (2026). *Binance public data* [Data set]. https://data.binance.vision

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd
ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794).

Fama, E. F. (1970). Efficient capital markets: A review of theory and empirical work. *The Journal of
Finance*, 25(2), 383–417.

Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts.
https://otexts.com/fpp3/

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly
efficient gradient boosting decision tree. In *Advances in Neural Information Processing Systems 30*
(pp. 3146–3154).

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer,
P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., &
Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12,
2825–2830.

Sprague, R. H., & Carlson, E. D. (1982). *Building effective decision support systems*. Prentice-Hall.

Triantaphyllou, E. (2000). *Multi-criteria decision making methods: A comparative study*. Springer.

Wilder, J. W. (1978). *New concepts in technical trading systems*. Trend Research.

## 15. Group contributions

| Member | Contribution |
|---|---|
| Chandra Venkata Sai Sarika | Evaluation engine (all 16 criteria), decision method (normalisation, weighted sum), the three user profiles, unit tests for evaluation and scoring. |
| Sai Dheeraj Reddy Yerragundu | Streamlit dashboard: weight sliders, score bar chart, heatmap, radar chart, predicted vs actual price chart and the "How does this work?" section. |
| Murli Mohan Sarika | Data loading, database, data cleaning, the 12 features, knowledge base (expert scores and rules R1–R4) with tests. |
| Vivall Merugu | Model base: the four models, hyperparameter tuning with time-series cross-validation, training pipeline and the naive baseline. |
