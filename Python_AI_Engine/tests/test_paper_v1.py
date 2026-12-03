"""Tests for the paper experiments (paper_v1): splits, baselines and attribution diagnostics.

Only lightweight pieces are tested here (no PyTorch, SHAP or data download), so CI stays fast.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

PAPER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper_v1")
if PAPER_DIR not in sys.path:
    sys.path.insert(0, PAPER_DIR)

import config  # noqa: E402
from baselines import buy_hold, ma_crossover, vix_rule  # noqa: E402
from data import make_window, synthetic_history  # noqa: E402
from diagnostics import attribution_summary, auroc, behaviour_summary, confusion_matrix  # noqa: E402


@pytest.fixture(scope="module")
def full():
    return synthetic_history(seed=3)


# ---------------------------------------------------------------- walk-forward splits
@pytest.mark.parametrize("window", list(config.WINDOWS))
def test_windows_are_chronological_and_do_not_overlap(full, window):
    train, val, test = make_window(full, window)
    assert train.index.max() < val.index.min()
    assert val.index.max() < test.index.min()
    assert len(train) > 1000 and len(val) > 200 and len(test) > 200


def test_scaling_uses_training_period_only(full):
    train, val, test = make_window(full, "covid_2020")
    # Training features span exactly [0, 1]; later periods are scaled with the same numbers
    assert np.allclose(train[config.FEATURES].min(), 0.0)
    assert np.allclose(train[config.FEATURES].max(), 1.0)
    raw = full.loc[test.index, "VIX_raw"]
    lo = full.loc[train.index, "VIX"].min()
    hi = full.loc[train.index, "VIX"].max()
    assert np.allclose(test["VIX"], (raw - lo) / (hi - lo))


def test_unscaled_columns_are_kept_for_rules_and_returns(full):
    train, _, _ = make_window(full, "bear_2022")
    pd.testing.assert_series_equal(train["Next_Ret"], full.loc[train.index, "Next_Ret"])
    assert (train["VIX_raw"] > 5).all()


# ---------------------------------------------------------------- baselines
def test_buy_hold_is_always_invested():
    assert buy_hold(pd.DataFrame(index=range(5))).tolist() == [1.0] * 5


def test_ma_crossover_follows_the_averages():
    df = pd.DataFrame({"SMA_50": [10, 9, 12], "SMA_200": [9, 10, 11]})
    assert ma_crossover(df).tolist() == [1.0, 0.0, 1.0]


def test_vix_rule_has_a_buffer_against_flip_flopping():
    df = pd.DataFrame({"VIX_raw": [15, 23, 20, 19, 17, 21]})
    # out above 22, stays out at 20/19 (not yet below 18), back in at 17, stays in at 21
    assert vix_rule(df).tolist() == [1, 0, 0, 0, 1, 1]


# ---------------------------------------------------------------- diagnostics
def test_attribution_summary_separates_position_from_market():
    names = config.STATE_NAMES
    sv = np.zeros((4, len(names)))
    sv[:, names.index(config.POSITION_FEATURE)] = 0.6   # decision driven by own position
    sv[:, 0] = -0.01                                     # tiny market effect
    s = attribution_summary(sv)
    assert s["pos_attr"] == pytest.approx(0.6)
    assert s["mam"] == pytest.approx(0.01)
    assert s["pdr"] == pytest.approx(60.0)


def test_attribution_summary_checks_shape():
    with pytest.raises(ValueError):
        attribution_summary(np.zeros((3, 2)))


def test_behaviour_summary_flags_constant_policies():
    assert behaviour_summary(np.ones(100))["constant"]
    assert behaviour_summary(np.zeros(100))["trades"] == 0
    mixed = behaviour_summary([0, 1] * 50)
    assert not mixed["constant"]
    assert mixed["invested_share"] == pytest.approx(0.5)
    assert mixed["trades"] == 99


def test_confusion_matrix_counts_and_scores():
    cm = confusion_matrix([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert (cm["tp"], cm["tn"], cm["fp"], cm["fn"]) == (2, 1, 1, 1)
    assert cm["accuracy"] == pytest.approx(0.6)
    assert cm["precision"] == pytest.approx(2 / 3)
    assert cm["recall"] == pytest.approx(2 / 3)


def test_auroc_basic_cases():
    assert auroc([3, 4, 1, 2], [1, 1, 0, 0]) == 1.0
    assert auroc([1, 2, 3, 4], [1, 1, 0, 0]) == 0.0
    assert auroc([1, 1, 1, 1], [1, 1, 0, 0]) == 0.5
    assert np.isnan(auroc([1, 2], [1, 1]))
