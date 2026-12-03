# Paper v1: detecting policy collapse in deep RL trading agents with feature attributions

This folder holds the experiments for the first paper built on the thesis.

**Question.** Deep RL trading agents often "collapse" into a policy that ignores the market:
always invested, always in cash, or simply repeating their previous position. Their training
curves can look like success. Can feature attributions (SHAP) measured on a **validation** year
flag these agents **before** their backtest is trusted, and do they add anything beyond simply
watching the agent's behaviour?

**Diagnostics** (see `diagnostics.py`):

| Score | Meaning |
|---|---|
| **Market Attribution Mass (MAM)** | Sum of mean \|SHAP\| over the 11 market features. Near zero = the decision ignores the market. |
| **Position Dominance Ratio (PDR)** | Mean \|SHAP\| of the agent's own position ÷ MAM. High = "keep doing what I'm already doing". |

## Design

- **Data:** S&P 500 (^GSPC) + VIX, daily, 1999–2025; the same 11 stationary features as the thesis (`v2_real_results/common.py`).
- **Walk-forward windows:** train on all data before the validation year, validate on one year, test on an unseen period. Scaling uses the training period only.

  | Window | Train | Validation | Test |
  |---|---|---|---|
  | `crisis_2008` | 2000–2006 | 2007 | 2008 – mid-2009 |
  | `covid_2020` | 2000–2018 | 2019 | 2020 |
  | `bear_2022` | 2000–2020 | 2021 | 2022 |
  | `bull_2024` | 2000–2022 | 2023 | 2024–2025 |

- **RL agents:** PPO, A2C, DQN (Stable-Baselines3), 5 seeds each, 200k steps, random one-year training episodes, real returns, 0.1% transaction cost (same environment as the thesis).
- **Baselines:** Buy & Hold, 50/200-day moving-average crossover, VIX rule (out above 22, back in below 18), logistic regression, random forest, XGBoost (with confusion matrices).
- **Honest test:** attribution scores are compared with simple behavioural checks (share of days in the majority action, number of trades) using AUROC for predicting a constant policy on the test period.

## Run it (any machine)

```bash
pip install -r requirements.txt
python data.py                     # download data (about 1 minute)
python baselines.py                # all baselines, a few minutes
python run_experiments.py          # 4 windows x 3 algorithms x 5 seeds = 60 runs
python analyze.py                  # tables, AUROC, figure
```

- About **1–2 minutes per run** on a modern CPU, so roughly **1–2 hours** for all 60 runs.
- Runs already finished are skipped, so you can stop and restart at any time.
- One window at a time: `python run_experiments.py --window covid_2020`
- Quick check that everything works (about 1 minute): `python data.py && python run_experiments.py --window covid_2020 --seeds 1 --smoke`
- Outputs go to `paper_v1/output/` (set `PAPER_OUT` to change it).

## Run it on Kaggle

1. Create a new **Notebook** on kaggle.com. In the right panel, turn **Internet ON** (needs a phone-verified account). CPU is enough; no GPU needed.
2. Paste and run these cells:

```python
!git clone -b paper-v1 https://github.com/Devangsinh84/AI_Trading_Platform.git
%cd AI_Trading_Platform/Python_AI_Engine/paper_v1
!pip install -q stable-baselines3 shap yfinance
import os; os.environ["PAPER_OUT"] = "/kaggle/working/paper_output"
```

```python
!python data.py && python baselines.py
```

```python
!python run_experiments.py          # or one window at a time: --window crisis_2008
```

```python
!python analyze.py
!cd /kaggle/working && zip -qr paper_output.zip paper_output
```

3. Download `paper_output.zip` from the **Output** panel and send it over for analysis.

If a session stops, run the `run_experiments.py` cell again: finished runs are skipped. To continue in a new session, upload the previous `paper_output` folder as a Kaggle dataset and copy it to `/kaggle/working/paper_output` first.
