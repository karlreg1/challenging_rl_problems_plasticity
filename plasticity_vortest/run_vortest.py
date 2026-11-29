"""Reproducible CartPole-v1 plasticity pre-test comparing Replay Ratio & Periodic Resets."""

import argparse
import csv
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

from dqn_agent import DQNAgent, DQNConfig


def set_global_seed(seed: int) -> None:
    """Fix all relevant RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def moving_average(values: List[float], window: int = 15) -> np.ndarray:
    """Compute causal moving average for smooth learning curves."""
    arr = np.asarray(values, dtype=np.float32)
    if len(arr) == 0:
        return arr
    cumsum = np.cumsum(np.insert(arr, 0, 0.0))
    out = np.empty_like(arr)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out[i] = (cumsum[i + 1] - cumsum[start]) / (i - start + 1)
    return out


def run_experiment(
    label: str,
    replay_ratio: int,
    reset_every: Optional[int],
    total_steps: int = 25_000,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """Run a single DQN training run on CartPole-v1 and return per-episode logs."""
    set_global_seed(seed)
    env = gym.make("CartPole-v1")
    obs_dim = int(env.observation_space.shape[0])
    n_actions = int(env.action_space.n)

    cfg = DQNConfig(
        obs_dim=obs_dim,
        n_actions=n_actions,
        replay_ratio=replay_ratio,
        reset_every=reset_every,
        seed=seed,
    )
    agent = DQNAgent(cfg, device=torch.device("cpu"))

    logs: List[Dict[str, float]] = []
    state, _ = env.reset(seed=seed)
    ep_return = 0.0
    ep_len = 0
    episode = 0

    for step in range(1, total_steps + 1):
        action = agent.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        agent.step(state, action, float(reward), next_state, terminated)
        ep_return += float(reward)
        ep_len += 1
        state = next_state

        if done:
            episode += 1
            dormant_frac = agent.compute_dormant_fraction(batch_size=256)
            logs.append(
                {
                    "run": label,
                    "replay_ratio": replay_ratio,
                    "reset_every": reset_every if reset_every is not None else 0,
                    "episode": episode,
                    "env_step": step,
                    "return": ep_return,
                    "ep_len": ep_len,
                    "dormant_fraction": dormant_frac,
                }
            )
            state, _ = env.reset()
            ep_return = 0.0
            ep_len = 0

    env.close()
    print(
        f"[{label}] Finished {total_steps} steps | Episodes: {episode} | "
        f"Last 10 avg return: {np.mean([r['return'] for r in logs[-10:]]):.1f} | "
        f"Final dormant frac: {logs[-1]['dormant_fraction']:.3f}"
    )
    return logs


def save_csv(all_logs: List[Dict[str, float]], csv_path: Path) -> None:
    """Write all episode logs to a CSV file."""
    fieldnames = [
        "run",
        "replay_ratio",
        "reset_every",
        "episode",
        "env_step",
        "return",
        "ep_len",
        "dormant_fraction",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_logs)


def load_csv(csv_path: Path) -> Dict[str, List[Dict[str, float]]]:
    """Load episode logs from CSV grouped by run label."""
    runs_data: Dict[str, List[Dict[str, float]]] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row["run"]
            runs_data.setdefault(label, []).append(
                {
                    "run": label,
                    "replay_ratio": int(row["replay_ratio"]),
                    "reset_every": int(row["reset_every"]),
                    "episode": int(row["episode"]),
                    "env_step": int(row["env_step"]),
                    "return": float(row["return"]),
                    "ep_len": int(row["ep_len"]),
                    "dormant_fraction": float(row["dormant_fraction"]),
                }
            )
    return runs_data


def _bin_metric(
    steps: np.ndarray, values: np.ndarray, bin_size: int = 1000, max_steps: int = 25_000
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate irregular episode metrics into uniform env-step bins (mean & std)."""
    edges = np.arange(0, max_steps + bin_size, bin_size)
    centers, means, stds = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (steps > lo) & (steps <= hi)
        if np.any(mask):
            centers.append((lo + hi) / 2.0)
            means.append(float(np.mean(values[mask])))
            stds.append(float(np.std(values[mask])))
    return np.asarray(centers), np.asarray(means), np.asarray(stds)


def plot_results(
    runs_data: Dict[str, List[Dict[str, float]]],
    plot_path: Path,
) -> None:
    """Generate a 2x2 evaluation figure: binned curves, reset markers, and summary bars."""
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 7.5), gridspec_kw={"width_ratios": [2.4, 1.0]}
    )
    ax_ret, ax_ret_bar = axes[0]
    ax_dorm, ax_dorm_bar = axes[1]

    reset_steps = [5000, 10000, 15000, 20000]
    labels, last20_means, final_dormant, colors = [], [], [], []

    for label, logs in runs_data.items():
        steps = np.asarray([r["env_step"] for r in logs], dtype=np.float32)
        returns = np.asarray([r["return"] for r in logs], dtype=np.float32)
        dormant = np.asarray([r["dormant_fraction"] * 100.0 for r in logs], dtype=np.float32)

        c_ret, m_ret, s_ret = _bin_metric(steps, returns, bin_size=1000)
        line = ax_ret.plot(c_ret, m_ret, label=label, linewidth=2.2)[0]
        color = line.get_color()
        ax_ret.fill_between(c_ret, np.maximum(0, m_ret - s_ret), m_ret + s_ret, color=color, alpha=0.15)

        c_dorm, m_dorm, s_dorm = _bin_metric(steps, dormant, bin_size=1000)
        ax_dorm.plot(c_dorm, m_dorm, label=label, color=color, linewidth=2.0)
        ax_dorm.fill_between(
            c_dorm, np.maximum(0, m_dorm - s_dorm), m_dorm + s_dorm, color=color, alpha=0.15
        )

        labels.append(label)
        colors.append(color)
        last20_means.append(float(np.mean(returns[-20:])))
        final_dormant.append(float(dormant[-1]))

    for idx, rs in enumerate(reset_steps):
        lbl = "Reset (every 5k)" if idx == 0 else None
        ax_ret.axvline(rs, color="gray", linestyle="--", linewidth=1.0, alpha=0.7, label=lbl)
        ax_dorm.axvline(rs, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)

    ax_ret.set_ylabel("Episode Return (1k-step bin ± std)")
    ax_ret.set_title("CartPole-v1 DQN: Replay Ratio & Periodic Resets")
    ax_ret.grid(True, alpha=0.3)
    ax_ret.legend(loc="upper left", fontsize=9)

    ax_dorm.set_xlabel("Environment Steps")
    ax_dorm.set_ylabel("Dormant ReLU Neurons (%)")
    ax_dorm.grid(True, alpha=0.3)

    x = np.arange(len(labels))
    bars_ret = ax_ret_bar.bar(x, last20_means, color=colors, alpha=0.85, width=0.55)
    ax_ret_bar.set_title("Final Performance (Last 20 Ep.)")
    ax_ret_bar.set_ylabel("Mean Return")
    ax_ret_bar.set_xticks(x)
    ax_ret_bar.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax_ret_bar.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars_ret, last20_means):
        ax_ret_bar.text(
            bar.get_x() + bar.get_width() / 2.0, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=9
        )

    bars_dorm = ax_dorm_bar.bar(x, final_dormant, color=colors, alpha=0.85, width=0.55)
    ax_dorm_bar.set_title("Final Dormant Neurons")
    ax_dorm_bar.set_ylabel("Dormant (%)")
    ax_dorm_bar.set_xticks(x)
    ax_dorm_bar.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax_dorm_bar.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars_dorm, final_dormant):
        ax_dorm_bar.text(
            bar.get_x() + bar.get_width() / 2.0, val + 0.3, f"{val:.1f}%", ha="center", va="bottom", fontsize=9
        )

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="CartPole-v1 Plasticity Pre-Test")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate vortest_returns.png from existing vortest_returns.csv",
    )
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    csv_path = out_dir / "vortest_returns.csv"
    plot_path = out_dir / "vortest_returns.png"

    if args.plot_only:
        runs_data = load_csv(csv_path)
        plot_results(runs_data, plot_path)
        print(f"Regenerated plot from {csv_path} -> {plot_path}")
        return

    total_steps = 25_000
    seed = 42

    configs = [
        ("RR=1 (no reset)", 1, None),
        ("RR=8 (no reset)", 8, None),
        ("RR=8 (reset_every=5000)", 8, 5000),
    ]

    runs_data: Dict[str, List[Dict[str, float]]] = {}
    all_logs: List[Dict[str, float]] = []

    for label, rr, reset_every in configs:
        logs = run_experiment(
            label=label,
            replay_ratio=rr,
            reset_every=reset_every,
            total_steps=total_steps,
            seed=seed,
        )
        runs_data[label] = logs
        all_logs.extend(logs)

    csv_path = out_dir / "vortest_returns.csv"
    plot_path = out_dir / "vortest_returns.png"
    save_csv(all_logs, csv_path)
    plot_results(runs_data, plot_path)
    print(f"Saved CSV to {csv_path}")
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()
