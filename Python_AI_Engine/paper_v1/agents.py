"""
RL agents (Stable-Baselines3) and a common "preference for being invested" score for SHAP.

  PPO, A2C: probability of choosing action 1 (invested) from the policy.
  DQN:      sigmoid(Q(s, invested) - Q(s, cash)). Rewards are scaled so that 1.0 = a 1% daily
            return, so a Q gap of 1 means "expects ~1% more from being invested".
The diagnostics use ratios and within-agent comparisons, so the different units do not
affect the Position Dominance Ratio.
"""
import numpy as np


def make_model(algo, env, seed, tensorboard_log=None):
    from stable_baselines3 import A2C, DQN, PPO
    common = dict(seed=seed, verbose=0, device="cpu", tensorboard_log=tensorboard_log)
    if algo == "ppo":   # same hyperparameters as the thesis (Section 3.7.2)
        return PPO("MlpPolicy", env, learning_rate=3e-4, gamma=0.99, clip_range=0.2, ent_coef=0.01, **common)
    if algo == "a2c":
        return A2C("MlpPolicy", env, learning_rate=7e-4, gamma=0.99, ent_coef=0.01, **common)
    if algo == "dqn":
        return DQN("MlpPolicy", env, learning_rate=1e-4, gamma=0.99, buffer_size=50_000,
                   learning_starts=5_000, exploration_fraction=0.2, exploration_final_eps=0.05,
                   target_update_interval=1_000, **common)
    raise ValueError(f"unknown algo {algo!r}")


def load_model(algo, path):
    from stable_baselines3 import A2C, DQN, PPO
    return {"ppo": PPO, "a2c": A2C, "dqn": DQN}[algo].load(path, device="cpu")


def invest_score_fn(model, algo):
    """Return f(states) -> preference for 'invested' on each row, as a numpy array."""
    import torch

    def f(X):
        X = np.asarray(X, dtype=np.float32)
        with torch.no_grad():
            obs_t, _ = model.policy.obs_to_tensor(X)
            if algo == "dqn":
                q = model.q_net(obs_t).cpu().numpy()
                return 1.0 / (1.0 + np.exp(-(q[:, 1] - q[:, 0])))
            dist = model.policy.get_distribution(obs_t)
            return dist.distribution.probs[:, 1].cpu().numpy()
    return f


def rollout(model, df):
    """Run the agent deterministically over a period, starting in cash.
    Returns (states it saw, positions it took)."""
    from trading_env_v2 import TradingEnvV2
    env = TradingEnvV2(df)
    obs, _ = env.reset()
    states, positions, done = [], [], False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        states.append(obs)
        positions.append(int(action))
        obs, _, done, _, _ = env.step(action)
    return np.array(states), np.array(positions, dtype=float)
