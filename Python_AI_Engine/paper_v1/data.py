"""
Data for the paper experiments: S&P 500 + VIX from 2000, the same 11 stationary features
as the thesis, and walk-forward splits scaled with statistics from the training period only.

Run once (needs internet):   python data.py
Offline smoke test:          python data.py --synthetic
"""
import argparse

import numpy as np
import pandas as pd

import config
from config import FEATURES, WINDOWS
from common import add_indicators  # from v2_real_results (put on the path by config)


def download(ticker, start=config.DATA_START, end=config.DATA_END):
    import yfinance as yf
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise SystemExit(f"[!] No data for {ticker}. Check the internet connection.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index.name = "Date"
    return df


def build_features(spx: pd.DataFrame, vix_close: pd.Series) -> pd.DataFrame:
    """Unscaled features for the whole history. All indicators only use past prices."""
    df = add_indicators(spx[["Open", "High", "Low", "Close", "Volume"]])
    df["VIX"] = vix_close.reindex(df.index).ffill()
    df["VIX_raw"] = df["VIX"]
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["SMA_200"] = df["Close"].rolling(200).mean()
    df["Target"] = (df["Next_Ret"] > 0).astype(int)
    cols = FEATURES + ["Close", "Next_Ret", "VIX_raw", "SMA_50", "SMA_200", "Target"]
    return df[cols].dropna()


def synthetic_history(start=config.DATA_START, end=config.DATA_END, seed=0) -> pd.DataFrame:
    """Fake S&P-like data with calm and turbulent stretches, for offline tests only."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end, inclusive="left", name="Date")
    n = len(dates)
    vol = np.where(rng.random(n) < 0.15, 0.02, 0.008)
    vol = pd.Series(vol).rolling(20, min_periods=1).mean().to_numpy()
    close = 1400 * np.cumprod(1 + rng.normal(0.0003, vol))
    spx = pd.DataFrame({"Open": close, "High": close * 1.004, "Low": close * 0.996, "Close": close,
                        "Volume": rng.integers(1e9, 5e9, n).astype(float)}, index=dates)
    vix = pd.Series(np.clip(vol * 1600 + rng.normal(0, 1.5, n), 9, 80), index=dates)
    return build_features(spx, vix)


def load_full(path=config.FULL_CSV) -> pd.DataFrame:
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def minmax_fit(train: pd.DataFrame):
    lo, hi = train[FEATURES].min(), train[FEATURES].max()
    span = (hi - lo).replace(0, 1.0)
    return lo, span


def minmax_apply(df: pd.DataFrame, lo, span) -> pd.DataFrame:
    out = df.copy()
    out[FEATURES] = (df[FEATURES] - lo) / span
    return out


def make_window(full: pd.DataFrame, name: str):
    """Return (train, val, test) for one window, scaled with the training period's min/max."""
    w = WINDOWS[name]
    parts = {k: full.loc[a:b] for k, (a, b) in w.items()}
    if any(len(p) == 0 for p in parts.values()):
        raise ValueError(f"Window {name} has an empty period; check the data dates.")
    lo, span = minmax_fit(parts["train"])
    return tuple(minmax_apply(parts[k], lo, span) for k in ("train", "val", "test"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="offline fake data for smoke tests")
    args = ap.parse_args()
    config.ensure_dirs()
    if args.synthetic:
        full = synthetic_history()
        print("[i] Using SYNTHETIC data (smoke test only, not for results).")
    else:
        print("[*] Downloading S&P 500 (^GSPC) and VIX (^VIX) from 2000...")
        full = build_features(download("^GSPC"), download("^VIX")["Close"])
    full.to_csv(config.FULL_CSV)
    print(f"[+] {len(full)} days, {full.index[0].date()} -> {full.index[-1].date()}  saved to {config.FULL_CSV}")
    for name in WINDOWS:
        tr, va, te = make_window(full, name)
        print(f"    {name:12s} train {len(tr):5d}  val {len(va):4d}  test {len(te):4d} days")
