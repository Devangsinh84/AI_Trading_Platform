"""
Train RL agents and compute their attribution diagnostics.

One "run" = one algorithm x one seed x one walk-forward window:
  1. train on the training period (random 1-year episodes, real returns, 0.1% cost)
  2. evaluate deterministically on validation and test (start in cash)
  3. explain the agent's preference for being invested with SHAP on both periods
  4. append one row to <OUT_DIR>/runs/rl_runs.csv and save positions + SHAP values

Runs already in rl_runs.csv are skipped, so the script can be stopped and restarted
(handy on Kaggle, where sessions time out).

Examples:
  python run_experiments.py --window covid_2020                 (3 algos x 5 seeds)
  python run_experiments.py --window all --algos ppo --seeds 1 2
  python run_experiments.py --window covid_2020 --smoke         (tiny, checks everything works)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import config
from agents import invest_score_fn, make_model, rollout
from common import backtest, performance_metrics
from data import load_full, make_window
from diagnostics import attribution_summary, behaviour_summary

RUNS_CSV = lambda: os.path.join(config.RUNS_DIR, "rl_runs.csv")  # noqa: E731


def done_keys():
    path = RUNS_CSV()
    if not os.path.exists(path):
        return set()
    df = pd.read_csv(path)
    return set(zip(df["window"], df["algo"], df["seed"].astype(int)))


def explain(score_fn, background, states, n_days, nsamples, rng):
    import shap
    idx = np.linspace(0, len(states) - 1, num=min(n_days, len(states))).astype(int)
    explainer = shap.KernelExplainer(score_fn, background)
    sv = np.asarray(explainer.shap_values(states[idx], nsamples=nsamples, silent=True))
    if sv.ndim == 3:
        sv = sv[..., 0]
    return idx, sv


def one_run(full, window, algo, seed, steps, shap_days, nsamples, background_n):
    from stable_baselines3.common.monitor import Monitor
    from trading_env_v2 import TradingEnvV2

    train, val, test = make_window(full, window)
    run_id = f"{window}__{algo}__s{seed}"
    run_dir = os.path.join(config.RUNS_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)

    t0 = time.time()
    env = Monitor(TradingEnvV2(train, random_start=True, episode_length=config.EPISODE_LENGTH))
    model = make_model(algo, env, seed)
    model.learn(total_timesteps=steps)
    model.save(os.path.join(run_dir, "model"))
    train_minutes = (time.time() - t0) / 60

    score_fn = invest_score_fn(model, algo)
    rng = np.random.default_rng(seed)
    train_states, _ = rollout(model, train)
    background = train_states[rng.choice(len(train_states), size=min(background_n, len(train_states)), replace=False)]

    row = {"window": window, "algo": algo, "seed": seed, "steps": steps,
           "train_minutes": round(train_minutes, 2)}
    for period, df in (("val", val), ("test", test)):
        states, positions = rollout(model, df)
        # The environment acts on every day except the last one, so compare both strategies
        # over exactly the same days.
        next_ret = df["Next_Ret"].to_numpy()[:len(positions)]
        values = backtest(positions, next_ret)
        metrics = performance_metrics(values, positions)
        ones = np.ones(len(positions))
        bh = performance_metrics(backtest(ones, next_ret), ones)
        idx, sv = explain(score_fn, background, states, shap_days, nsamples, rng)

        row.update({f"{period}_{k}": v for k, v in metrics.items()})
        row[f"{period}_bh_sharpe"] = bh["Sharpe ratio"]
        row[f"{period}_sharpe_gap"] = metrics["Sharpe ratio"] - bh["Sharpe ratio"]
        row.update({f"{period}_{k}": v for k, v in behaviour_summary(positions).items()})
        row.update({f"{period}_{k}": v for k, v in attribution_summary(sv).items()})
        row[f"{period}_score_std"] = float(np.std(score_fn(states)))

        np.save(os.path.join(run_dir, f"{period}_positions.npy"), positions)
        pd.DataFrame(sv, columns=config.STATE_NAMES, index=df.index[idx]).assign(
            VIX_raw=df["VIX_raw"].to_numpy()[idx]).to_csv(os.path.join(run_dir, f"{period}_shap.csv"))

    path = RUNS_CSV()
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="all", help="window name or 'all'")
    ap.add_argument("--algos", nargs="+", default=config.ALGOS)
    ap.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    ap.add_argument("--steps", type=int, default=config.DEFAULT_STEPS)
    ap.add_argument("--smoke", action="store_true", help="tiny settings to check the pipeline runs")
    args = ap.parse_args()

    config.ensure_dirs()
    if args.smoke:
        args.steps, shap_days, nsamples, bg = 2_000, 5, 30, 10
    else:
        shap_days, nsamples, bg = config.SHAP_DAYS, config.SHAP_NSAMPLES, config.SHAP_BACKGROUND

    windows = list(config.WINDOWS) if args.window == "all" else [args.window]
    full = load_full()
    done = done_keys()
    todo = [(w, a, s) for w in windows for a in args.algos for s in args.seeds if (w, a, s) not in done]
    print(f"[*] {len(todo)} runs to do ({len(done)} already done), {args.steps:,} steps each.")
    for i, (w, a, s) in enumerate(todo, 1):
        t0 = time.time()
        r = one_run(full, w, a, s, args.steps, shap_days, nsamples, bg)
        print(f"[{i}/{len(todo)}] {w} {a} seed {s}: test Sharpe {r['test_Sharpe ratio']:.2f} "
              f"(B&H {r['test_bh_sharpe']:.2f}), invested {r['test_invested_share']:.0%}, "
              f"MAM {r['val_mam']:.4f}, PDR {r['val_pdr']:.2f}  [{(time.time() - t0) / 60:.1f} min]")
    print(f"[+] Results in {RUNS_CSV()}")
