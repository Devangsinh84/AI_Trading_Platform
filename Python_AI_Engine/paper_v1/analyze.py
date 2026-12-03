"""
Analyse the experiments for the paper.

Main question: do attribution diagnostics measured on the VALIDATION year predict that an agent
will behave as a constant ("collapsed") policy on the unseen TEST period, and do they add
anything beyond simple behavioural checks on the validation year?

Run:  python analyze.py
Output (in <OUT_DIR>/figures):
  results_by_window.csv     mean/std of test metrics per window and algorithm, with baselines
  diagnostic_auc.csv        AUROC of each validation signal for predicting test collapse
  pdr_vs_mam.png            the two attribution scores, coloured by test behaviour
  summary.txt               the numbers quoted in the paper
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from diagnostics import auroc


def signal_table(rl):
    """Validation-year signals; higher = 'more likely to collapse'."""
    label = rl["test_constant"].astype(bool)
    signals = {
        # attribution-based
        "Low market attribution (-MAM)": -rl["val_mam"],
        "Position dominance (PDR)": rl["val_pdr"],
        # behaviour-based (what you can see without SHAP)
        "Constant on validation (majority share)": rl["val_majority_share"],
        "Few validation trades (-trades)": -rl["val_trades"],
        "Low score variability (-std)": -rl["val_score_std"],
    }
    rows = [{"signal": k, "auroc": auroc(v, label)} for k, v in signals.items()]
    return pd.DataFrame(rows), int(label.sum()), int((~label).sum())


def main():
    runs = os.path.join(config.RUNS_DIR, "rl_runs.csv")
    if not os.path.exists(runs):
        raise SystemExit(f"[!] {runs} not found. Run run_experiments.py first.")
    os.makedirs(config.FIG_DIR, exist_ok=True)
    rl = pd.read_csv(runs)
    lines = [f"RL runs: {len(rl)}  (windows: {rl['window'].nunique()}, algos: {sorted(rl['algo'].unique())})"]

    # 1. Performance per window and algorithm (test period)
    cols = {"test_Sharpe ratio": "sharpe", "test_Cumulative return (%)": "return_pct",
            "test_Maximum drawdown (%)": "max_dd_pct", "test_invested_share": "invested",
            "test_constant": "constant"}
    perf = rl.groupby(["window", "algo"])[list(cols)].agg(["mean", "std"]).round(3)
    perf.columns = [f"{cols[a]}_{b}" for a, b in perf.columns]
    base_path = os.path.join(config.RUNS_DIR, "baselines.csv")
    if os.path.exists(base_path):
        base = pd.read_csv(base_path)
        base = base[base["period"] == "test"].set_index(["window", "strategy"])[
            ["Sharpe ratio", "Cumulative return (%)", "Maximum drawdown (%)"]]
        base.to_csv(os.path.join(config.FIG_DIR, "baselines_test.csv"))
    perf.to_csv(os.path.join(config.FIG_DIR, "results_by_window.csv"))
    beat = (rl["test_sharpe_gap"] > 0).mean()
    lines.append(f"Share of RL agents with higher test Sharpe than Buy & Hold: {beat:.0%}")
    lines.append(f"Share of RL agents that are constant on test: {rl['test_constant'].mean():.0%}")

    # 2. Can validation signals predict test collapse?
    table, n_pos, n_neg = signal_table(rl)
    table.to_csv(os.path.join(config.FIG_DIR, "diagnostic_auc.csv"), index=False)
    lines.append(f"Collapse prediction: {n_pos} collapsed vs {n_neg} non-collapsed agents on test")
    lines += [f"  {r.signal:42s} AUROC {r.auroc:.3f}" for r in table.itertuples()]

    # 3. Figure: the two attribution scores
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for flag, colour, lab in ((False, "#2563eb", "Trades on test"), (True, "#dc2626", "Constant on test")):
        d = rl[rl["test_constant"].astype(bool) == flag]
        ax.scatter(d["val_mam"] + 1e-6, d["val_pdr"] + 1e-6, c=colour, label=lab, alpha=0.75, s=28)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Market Attribution Mass on validation (log)")
    ax.set_ylabel("Position Dominance Ratio on validation (log)")
    ax.set_title("Attribution diagnostics vs. behaviour on the unseen test period")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIG_DIR, "pdr_vs_mam.png"), dpi=200)

    text = "\n".join(lines)
    with open(os.path.join(config.FIG_DIR, "summary.txt"), "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\n[+] Tables and figures in {config.FIG_DIR}")


if __name__ == "__main__":
    main()
