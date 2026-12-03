"""
Attribution-based collapse diagnostics.

For each agent we explain its preference for being invested on a set of days with SHAP and
summarise the attributions with two numbers:

  Market Attribution Mass (MAM) = sum over the 11 market features of mean |SHAP|
        How much the market moves the decision at all. Near zero = the policy ignores the market.

  Position Dominance Ratio (PDR) = mean |SHAP(position)| / MAM
        How much the decision depends on the agent's own current position compared with the
        market. High = "keep doing what I'm already doing" (self-referential policy).

Behavioural statistics (share of days invested, trades, constant-policy flag) are computed
too, so the analysis can check whether attributions add anything beyond simply watching
what the agent does.
"""
import numpy as np

from config import CONSTANT_POLICY_SHARE, POSITION_FEATURE, STATE_NAMES


def attribution_summary(shap_values, names=STATE_NAMES, position=POSITION_FEATURE, eps=1e-12):
    """shap_values: array (n_days, n_features) in the order of `names`."""
    sv = np.abs(np.asarray(shap_values, dtype=float))
    if sv.ndim != 2 or sv.shape[1] != len(names):
        raise ValueError(f"expected shape (n, {len(names)}), got {sv.shape}")
    mean_abs = sv.mean(axis=0)
    pos_idx = names.index(position)
    pos = float(mean_abs[pos_idx])
    mam = float(mean_abs.sum() - pos)
    return {
        "mam": mam,
        "pos_attr": pos,
        "pdr": pos / (mam + eps),
        "total_attr": float(mean_abs.sum()),
    }


def behaviour_summary(positions, share=CONSTANT_POLICY_SHARE):
    p = np.asarray(positions, dtype=float)
    invested = float(p.mean()) if len(p) else 0.0
    majority = max(invested, 1 - invested)
    trades = int(np.abs(np.diff(np.concatenate([[0.0], p]))).sum())
    return {
        "invested_share": invested,
        "majority_share": majority,
        "trades": trades,
        "constant": bool(majority >= share),
    }


def confusion_matrix(y_true, y_pred):
    """2x2 confusion matrix as a dict (positive class = 'up day')."""
    t = np.asarray(y_true).astype(int)
    p = np.asarray(y_pred).astype(int)
    tp = int(((t == 1) & (p == 1)).sum())
    tn = int(((t == 0) & (p == 0)).sum())
    fp = int(((t == 0) & (p == 1)).sum())
    fn = int(((t == 1) & (p == 0)).sum())
    n = max(len(t), 1)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "accuracy": (tp + tn) / n,
            "precision": precision, "recall": recall, "f1": f1}


def auroc(score, label):
    """Probability that a random positive gets a higher score than a random negative (ties = 0.5)."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return (greater + 0.5 * ties) / (len(pos) * len(neg))
