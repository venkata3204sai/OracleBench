"""Runs the whole DSS back end: data -> features -> train -> evaluate -> database.

OWNER: Vivall Merugu
STATUS: DONE (extend it if you add steps, e.g. tuning output)

Usage:
    python run_pipeline.py              # uses data/raw/btcusdt_1m.csv
    python run_pipeline.py --download   # re-downloads the data from Binance first
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from dss import db
from dss.config import PRICE_COL, RAW_CSV, TARGET_COL, TIMESTAMP_COL
from dss.data_loader import download_raw, load_raw_csv
from dss.evaluate import CRITERIA_KEYS, PLACEHOLDER_CRITERIA, evaluate_model
from dss.features import build_features, clean_prices, feature_columns
from dss.models import chronological_split, train_models


def main(download: bool = False) -> None:
    t0 = time.perf_counter()
    db.init_db()

    print("1/5 Loading price data")
    prices = download_raw() if download or not RAW_CSV.exists() else load_raw_csv()
    db.save_prices(prices)

    print("2/5 Cleaning + building features")
    features = build_features(clean_prices(prices))
    db.save_features(features)
    cols = feature_columns(features)
    print(f"    {len(features):,} rows, {len(cols)} features: {cols}")

    print("3/5 Splitting chronologically")
    train, test = chronological_split(features)
    print(f"    train {train[TIMESTAMP_COL].min()} -> {train[TIMESTAMP_COL].max()} ({len(train):,} rows)")
    print(f"    test  {test[TIMESTAMP_COL].min()} -> {test[TIMESTAMP_COL].max()} ({len(test):,} rows)")

    print("4/5 Training models")
    trained = train_models(train[cols], train[TARGET_COL])

    print("5/5 Evaluating models on the 16 criteria")
    results, predictions = [], []
    for name, model in trained.items():
        run_id = db.save_model_run(name, model.params, model.train_time_s, len(train))
        scores = evaluate_model(model, train[cols], train[TARGET_COL], test[cols], test[TARGET_COL], test[PRICE_COL])
        missing = set(CRITERIA_KEYS) - set(scores)
        if missing:
            raise ValueError(f"{name}: evaluate_model did not return {sorted(missing)}")
        results += [{"run_id": run_id, "model_name": name, "criterion": k, "value": v} for k, v in scores.items()]
        predictions.append(pd.DataFrame({
            "timestamp": test[TIMESTAMP_COL],
            "model_name": name,
            "close": test[PRICE_COL],
            "actual": test[TARGET_COL],
            "predicted": model.estimator.predict(test[cols]),
        }))
        print(f"    {name:<18} accuracy={scores['accuracy']:.3f}  rmse={scores['rmse']:.4f}  "
              f"train={model.train_time_s:.1f}s")

    db.replace_evaluation(pd.DataFrame(results))
    db.replace_predictions(pd.concat(predictions, ignore_index=True))

    if PLACEHOLDER_CRITERIA:
        print(f"NOTE: placeholder criteria (not measured yet): {sorted(PLACEHOLDER_CRITERIA)}")
    print(f"Done in {time.perf_counter() - t0:.0f}s. Now run:  streamlit run dss/app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="re-download price data from Binance")
    main(parser.parse_args().download)
