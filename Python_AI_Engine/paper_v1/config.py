"""
Settings for the paper experiments (preprint v1).

Research question: can feature attributions (SHAP) detect when a deep RL trading agent has
"collapsed" into a policy that ignores the market, before its backtest is trusted?

Everything shared with the thesis v2 pipeline (indicators, backtest, metrics, trading
environment) is imported from ../v2_real_results so the two stay identical.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V2_DIR = os.path.join(os.path.dirname(HERE), "v2_real_results")
if V2_DIR not in sys.path:
    sys.path.insert(0, V2_DIR)

from common import FEATURES, FEATURE_LABELS, TRANSACTION_COST, TRADING_DAYS  # noqa: E402,F401

# Where data and results go. On Kaggle set PAPER_OUT=/kaggle/working so outputs can be downloaded.
OUT_DIR = os.environ.get("PAPER_OUT", os.path.join(HERE, "output"))
DATA_DIR = os.path.join(OUT_DIR, "data")
RUNS_DIR = os.path.join(OUT_DIR, "runs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
FULL_CSV = os.path.join(DATA_DIR, "spx_vix_features.csv")

DATA_START = "1999-01-01"   # one extra year so 200-day indicators are ready by 2000
DATA_END = "2026-01-01"
VIX_REGIME_THRESHOLD = 20.0

# Walk-forward windows. Training always uses only data BEFORE the validation year,
# validation is the year before the test period, and the test period is never used for
# any choice (model selection, thresholds, scaling).
WINDOWS = {
    "crisis_2008": {"train": ("2000-01-01", "2006-12-31"), "val": ("2007-01-01", "2007-12-31"),
                    "test": ("2008-01-01", "2009-06-30")},
    "covid_2020":  {"train": ("2000-01-01", "2018-12-31"), "val": ("2019-01-01", "2019-12-31"),
                    "test": ("2020-01-01", "2020-12-31")},
    "bear_2022":   {"train": ("2000-01-01", "2020-12-31"), "val": ("2021-01-01", "2021-12-31"),
                    "test": ("2022-01-01", "2022-12-31")},
    "bull_2024":   {"train": ("2000-01-01", "2022-12-31"), "val": ("2023-01-01", "2023-12-31"),
                    "test": ("2024-01-01", "2025-12-31")},
}

ALGOS = ["ppo", "a2c", "dqn"]
SEEDS = [1, 2, 3, 4, 5]
DEFAULT_STEPS = 200_000      # same training length as the thesis runs
EPISODE_LENGTH = 252          # training episodes: one trading year from a random start

# SHAP settings (KernelExplainer, same method as the thesis)
SHAP_BACKGROUND = 50          # training states used as the reference distribution
SHAP_DAYS = 100               # days explained per period (validation and test)
SHAP_NSAMPLES = 200

# A policy is "constant" on a period if it takes its majority action on at least this share of days.
CONSTANT_POLICY_SHARE = 0.95

POSITION_FEATURE = "Position"
STATE_NAMES = FEATURES + [POSITION_FEATURE]


def ensure_dirs():
    for d in (OUT_DIR, DATA_DIR, RUNS_DIR, FIG_DIR):
        os.makedirs(d, exist_ok=True)
