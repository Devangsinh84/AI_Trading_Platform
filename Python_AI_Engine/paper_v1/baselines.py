"""
Non-RL baselines for every window: Buy & Hold, moving-average crossover, a VIX-threshold rule,
and three classifiers (logistic regression, random forest, XGBoost) that are invested on days
they predict "up". Classifiers also get a confusion matrix on the test period.

Run:  python baselines.py            (all windows)
Output: <OUT_DIR>/runs/baselines.csv and baselines_confusion.json
"""
import json
import os

import numpy as np
import pandas as pd

import config
from config import FEATURES, WINDOWS
from common import backtest, performance_metrics
from data import load_full, make_window
from diagnostics import behaviour_summary, confusion_matrix


def buy_hold(df):
    return np.ones(len(df))


def ma_crossover(df):
    """Invested while the 50-day average is above the 200-day average (unscaled prices)."""
    return (df["SMA_50"] > df["SMA_200"]).astype(float).to_numpy()


def vix_rule(df, enter_below=18.0, exit_above=22.0):
    """Invested in calm markets. Leave when VIX > 22, come back when VIX < 18 (avoids flip-flopping)."""
    out = []
    invested = True
    for v in df["VIX_raw"].to_numpy():
        if invested and v > exit_above:
            invested = False
        elif not invested and v < enter_below:
            invested = True
        out.append(1.0 if invested else 0.0)
    return np.array(out)


def classifier_models(seed=0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    models = {
        "logreg": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=5, random_state=seed, n_jobs=-1),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1,
                                          random_state=seed, eval_metric="logloss")
    except ImportError:
        print("[i] xgboost not installed; skipping the XGBoost baseline.")
    return models


def evaluate(name, window, period, df, positions, extra=None):
    values = backtest(positions, df["Next_Ret"].to_numpy())
    row = {"window": window, "period": period, "strategy": name}
    row.update(performance_metrics(values, positions))
    row.update({f"beh_{k}": v for k, v in behaviour_summary(positions).items()})
    if extra:
        row.update(extra)
    return row


def run_window(full, window):
    train, val, test = make_window(full, window)
    rows, confusion = [], {}
    for name, fn in (("buy_hold", buy_hold), ("ma_crossover", ma_crossover), ("vix_rule", vix_rule)):
        for period, df in (("val", val), ("test", test)):
            rows.append(evaluate(name, window, period, df, fn(df)))
    for name, model in classifier_models().items():
        model.fit(train[FEATURES], train["Target"])
        for period, df in (("val", val), ("test", test)):
            pred = model.predict(df[FEATURES]).astype(float)
            cm = confusion_matrix(df["Target"], pred)
            rows.append(evaluate(name, window, period, df, pred,
                                 {f"cm_{k}": v for k, v in cm.items()}))
            if period == "test":
                confusion[f"{window}/{name}"] = cm
    return rows, confusion


if __name__ == "__main__":
    config.ensure_dirs()
    full = load_full()
    all_rows, all_cm = [], {}
    for window in WINDOWS:
        rows, cm = run_window(full, window)
        all_rows += rows
        all_cm.update(cm)
        test_rows = [r for r in rows if r["period"] == "test"]
        print(f"\n=== {window} (test) ===")
        print(pd.DataFrame(test_rows)[["strategy", "Cumulative return (%)", "Sharpe ratio",
                                       "Maximum drawdown (%)", "Number of trades"]].to_string(index=False))
    out = pd.DataFrame(all_rows)
    out.to_csv(os.path.join(config.RUNS_DIR, "baselines.csv"), index=False)
    with open(os.path.join(config.RUNS_DIR, "baselines_confusion.json"), "w") as f:
        json.dump(all_cm, f, indent=2)
    print(f"\n[+] Saved baselines to {config.RUNS_DIR}")
