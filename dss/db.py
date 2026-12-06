"""SQLite database: the "data management" part of the DSS.

STATUS: DONE (owner for questions: Murli)

Tables
------
PriceData          raw 1-minute candles                 (timestamp, open, high, low, close, volume, source)
Features           model inputs + target                (timestamp, close, <feature columns...>, target)
ModelRuns          one row per trained model            (run_id, model_name, trained_at, hyperparameters, train_time_s, n_train)
EvaluationResults  raw score of each model per criterion (run_id, model_name, criterion, value)
Predictions        test-set predictions for the charts  (timestamp, model_name, close, actual, predicted)

Every function takes an optional db_path so tests can use a temporary database.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from dss.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS PriceData (
    timestamp TEXT PRIMARY KEY,
    open REAL, high REAL, low REAL, close REAL, volume REAL,
    source TEXT
);
CREATE TABLE IF NOT EXISTS ModelRuns (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    trained_at TEXT NOT NULL,
    hyperparameters TEXT,
    train_time_s REAL,
    n_train INTEGER
);
CREATE TABLE IF NOT EXISTS EvaluationResults (
    run_id INTEGER REFERENCES ModelRuns(run_id),
    model_name TEXT NOT NULL,
    criterion TEXT NOT NULL,
    value REAL,
    PRIMARY KEY (model_name, criterion)
);
CREATE TABLE IF NOT EXISTS Predictions (
    timestamp TEXT,
    model_name TEXT,
    close REAL,
    actual REAL,
    predicted REAL
);
"""
# Features is created by pandas (its columns change as features are added).


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Opens a raw connection. Remember to close it; prefer `with connect() as con:`."""
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path)


@contextmanager
def connect(db_path: Path | str | None = None):
    """`with connect() as con:` commits on success, rolls back on error, and always closes the file.
    (A plain `with sqlite3.connect(...)` does NOT close it, which locks the file on Windows.)"""
    con = get_connection(db_path)
    try:
        with con:
            yield con
    finally:
        con.close()


def init_db(db_path=None) -> None:
    with connect(db_path) as con:
        con.executescript(SCHEMA)


def _ts_to_text(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")
    return out


def _text_to_ts(df: pd.DataFrame) -> pd.DataFrame:
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


# ---- PriceData ---------------------------------------------------------
def save_prices(prices: pd.DataFrame, source: str = "binance", db_path=None) -> None:
    df = _ts_to_text(prices[["timestamp", "open", "high", "low", "close", "volume"]])
    df["source"] = source
    with connect(db_path) as con:
        con.execute("DELETE FROM PriceData")
        df.to_sql("PriceData", con, if_exists="append", index=False)


def load_prices(db_path=None) -> pd.DataFrame:
    with connect(db_path) as con:
        return _text_to_ts(pd.read_sql("SELECT * FROM PriceData ORDER BY timestamp", con))


# ---- Features ----------------------------------------------------------
def save_features(features: pd.DataFrame, db_path=None) -> None:
    with connect(db_path) as con:
        _ts_to_text(features).to_sql("Features", con, if_exists="replace", index=False)


def load_features(db_path=None) -> pd.DataFrame:
    with connect(db_path) as con:
        return _text_to_ts(pd.read_sql("SELECT * FROM Features ORDER BY timestamp", con))


# ---- ModelRuns ---------------------------------------------------------
def save_model_run(model_name: str, hyperparameters: dict, train_time_s: float, n_train: int, db_path=None) -> int:
    """Stores one training run and returns its run_id."""
    with connect(db_path) as con:
        cur = con.execute(
            "INSERT INTO ModelRuns (model_name, trained_at, hyperparameters, train_time_s, n_train) VALUES (?, ?, ?, ?, ?)",
            (
                model_name,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                json.dumps(hyperparameters, default=str),
                float(train_time_s),
                int(n_train),
            ),
        )
        return int(cur.lastrowid)


def load_model_runs(db_path=None) -> pd.DataFrame:
    with connect(db_path) as con:
        return pd.read_sql("SELECT * FROM ModelRuns ORDER BY run_id", con)


# ---- EvaluationResults -------------------------------------------------
def replace_evaluation(results: pd.DataFrame, db_path=None) -> None:
    """results: long format with columns run_id, model_name, criterion, value. Replaces the previous results."""
    with connect(db_path) as con:
        con.execute("DELETE FROM EvaluationResults")
        results[["run_id", "model_name", "criterion", "value"]].to_sql(
            "EvaluationResults", con, if_exists="append", index=False
        )


def load_evaluation(db_path=None) -> pd.DataFrame:
    """Long format: model_name, criterion, value. Empty DataFrame if the pipeline has not run yet."""
    path = Path(db_path or DB_PATH)
    if not path.exists():
        return pd.DataFrame(columns=["model_name", "criterion", "value"])
    with connect(path) as con:
        con.executescript(SCHEMA)
        return pd.read_sql("SELECT model_name, criterion, value FROM EvaluationResults", con)


# ---- Predictions -------------------------------------------------------
def replace_predictions(predictions: pd.DataFrame, db_path=None) -> None:
    with connect(db_path) as con:
        con.execute("DELETE FROM Predictions")
        _ts_to_text(predictions[["timestamp", "model_name", "close", "actual", "predicted"]]).to_sql(
            "Predictions", con, if_exists="append", index=False
        )


def load_predictions(db_path=None) -> pd.DataFrame:
    path = Path(db_path or DB_PATH)
    if not path.exists():
        return pd.DataFrame(columns=["timestamp", "model_name", "close", "actual", "predicted"])
    with connect(path) as con:
        con.executescript(SCHEMA)
        return _text_to_ts(pd.read_sql("SELECT * FROM Predictions ORDER BY timestamp", con))
