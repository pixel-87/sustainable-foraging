#!/usr/bin/env python3
"""Compare MARL benchmark runs using IQM + 95% bootstrap CIs and generate paper figures.

Outputs (written to ``--out-dir``, default ``logs``):
  1. ``summary_table.txt``   : Plain-text Markdown summary table (IQM [95% CI] per preset & algorithm)
  2. ``training_curves.png`` : Episode Length & Food Remaining curves for N=2 (fair) and N=4 (fair_4p)
  3. ``food_trajectory.png`` : In-episode continuous food stock r_t (t=0..500) collapse vs. equilibrium
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import matplotlib
import numpy as np
from sustainable_foraging.foraging import AECForagingEnv
from sustainable_foraging.foraging.aecEnvironment import Action
from sustainable_foraging.foraging.sustainable_benchmark import (
    get_preset,
    get_seeds,
    list_presets,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ---------------------------------------------------------------------------
# Statistics: Exact continuous IQM (rliable definition) & Bootstrap 95% CI
# ---------------------------------------------------------------------------


def interquartile_mean(values: np.ndarray, axis: int = 0) -> np.ndarray:
    """Compute exact continuous Interquartile Mean (middle 50%) along ``axis``."""
    arr = np.moveaxis(np.asarray(values, dtype=float), axis, 0)
    n = arr.shape[0]
    if n == 0:
        return np.full(arr.shape[1:], np.nan, dtype=float)
    if n <= 2:
        return np.mean(arr, axis=0)

    sorted_arr = np.sort(arr, axis=0)
    lo, hi = 0.25 * n, 0.75 * n
    idx = np.arange(n, dtype=float)
    weights = np.clip(np.minimum(idx + 1.0, hi) - np.maximum(idx, lo), 0.0, 1.0)
    weights /= weights.sum()
    return np.tensordot(weights, sorted_arr, axes=([0], [0]))


def bootstrap_iqm_ci(
    values: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(iqm, ci_low, ci_high)`` along axis 0 via percentile bootstrap."""
    arr = np.asarray(values, dtype=float)
    point = interquartile_mean(arr, axis=0)
    n = arr.shape[0]
    if n <= 1:
        return point, np.array(point, copy=True), np.array(point, copy=True)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_iqm = interquartile_mean(arr[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    low = np.quantile(boot_iqm, alpha, axis=0)
    high = np.quantile(boot_iqm, 1.0 - alpha, axis=0)
    return point, low, high


# ---------------------------------------------------------------------------
# Run Loading & Variant-Aware Labeling
# ---------------------------------------------------------------------------


def format_run_label(config: dict[str, Any], fallback_name: str) -> str:
    """Build a human-readable label that distinguishes SVO, PAA, and GRU variants."""
    lib = str(config.get("library", "")).upper()
    algo = str(config.get("algorithm", "")).upper()
    if lib and algo:
        base = f"{lib}/{algo}"
    elif algo:
        base = algo
    else:
        base = fallback_name.split("_")[0].upper()

    tags: list[str] = []
    beta = config.get("adalign_beta")
    if beta is not None and float(beta) != 0.0:
        tags.append(f"PAA({float(beta):g})")
    if config.get("recurrent"):
        tags.append("GRU")
    svo = config.get("svo_angle")
    if svo is not None and float(svo) != 0.0:
        tags.append(f"SVO({float(svo):g}deg)")

    return "+".join([base, *tags])


def load_run(run_dir: Path) -> dict[str, Any] | None:
    csv_path = run_dir / "metrics.csv"
    cfg_path = run_dir / "config.json"
    if not csv_path.exists():
        return None

    config: dict[str, Any] = {}
    if cfg_path.exists():
        with open(cfg_path) as f:
            config = json.load(f)

    ts, rew, food, leng, rem = [], [], [], [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            ts.append(int(float(row.get("timestep", 0) or 0)))
            rew.append(float(row.get("reward_total", 0) or 0))
            food.append(float(row.get("foods_collected", 0) or 0))
            leng.append(float(row.get("length", 0) or 0))
            rem.append(float(row.get("food_remaining_end", 0) or 0))

    if not ts:
        return None

    env_cfg = config.get("environment", {})
    preset = str(config.get("preset", "unknown"))
    players = int(env_cfg.get("players", 2))
    max_num_food = float(env_cfg.get("max_num_food", players))

    return {
        "run_dir": run_dir,
        "config": config,
        "preset": preset,
        "players": players,
        "max_num_food": max_num_food,
        "label": format_run_label(config, run_dir.name),
        "ts": np.asarray(ts, dtype=float),
        "reward": np.asarray(rew, dtype=float),
        "length": np.asarray(leng, dtype=float),
        "sustainability": np.asarray(rem, dtype=float),
        "foods_collected": np.asarray(food, dtype=float),
    }


def _final_window_mean(arr: np.ndarray, frac: float = 0.1) -> float:
    tail = max(1, int(len(arr) * frac))
    return float(np.mean(arr[-tail:]))


def _smooth_series(values: np.ndarray, window: int = 5) -> np.ndarray:
    if len(values) < window or window <= 1:
        return values
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    out = np.convolve(padded, np.ones(window) / window, mode="valid")
    return out[: len(values)]


# ---------------------------------------------------------------------------
# Summary Table (Plain-Text Markdown)
# ---------------------------------------------------------------------------


def build_summary_table(
    runs: list[dict[str, Any]],
    *,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> str:
    """Build a plain-text Markdown summary table grouped by preset (IQM + 95% bootstrap CI)."""
    by_preset: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    preset_players: dict[str, int] = {}
    for r in runs:
        by_preset[r["preset"]][r["label"]].append(r)
        preset_players[r["preset"]] = r["players"]

    preset_order = sorted(by_preset.keys(), key=lambda p: (preset_players.get(p, 99), p))
    lines: list[str] = [
        "# Sustainable Foraging Benchmark Summary (IQM [95% Bootstrap CI])",
        "",
    ]

    for preset in preset_order:
        n_agents = preset_players[preset]
        lines.append(f"## Preset: {preset} (N={n_agents})")
        lines.append("")
        lines.append("| Algorithm | Seeds | Episode Length | Food Remaining | Episodic Reward |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")

        rows: list[tuple[float, str]] = []
        for label, group_runs in sorted(by_preset[preset].items()):
            len_vals = np.array([_final_window_mean(r["length"]) for r in group_runs])
            sus_vals = np.array([_final_window_mean(r["sustainability"]) for r in group_runs])
            rew_vals = np.array([_final_window_mean(r["reward"]) for r in group_runs])

            len_iqm, len_lo, len_hi = bootstrap_iqm_ci(len_vals, n_bootstrap=n_bootstrap, seed=seed)
            sus_iqm, sus_lo, sus_hi = bootstrap_iqm_ci(sus_vals, n_bootstrap=n_bootstrap, seed=seed)
            rew_iqm, rew_lo, rew_hi = bootstrap_iqm_ci(rew_vals, n_bootstrap=n_bootstrap, seed=seed)

            row_str = (
                f"| {label} | {len(group_runs)} | "
                f"{float(len_iqm):.2f} [{float(len_lo):.2f}, {float(len_hi):.2f}] | "
                f"{float(sus_iqm):.2f} [{float(sus_lo):.2f}, {float(sus_hi):.2f}] | "
                f"{float(rew_iqm):.2f} [{float(rew_lo):.2f}, {float(rew_hi):.2f}] |"
            )
            rows.append((float(len_iqm), row_str))

        rows.sort(key=lambda item: item[0], reverse=True)
        lines.extend(row for _, row in rows)
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Figure 1: Training Curves (Episode Length & Food Remaining for N=2 & N=4)
# ---------------------------------------------------------------------------


def plot_training_curves(
    runs: list[dict[str, Any]],
    out_path: Path,
    *,
    n_bins: int = 50,
    n_bootstrap: int = 2000,
    max_timesteps: int | None = None,
    seed: int = 0,
) -> Path:
    """Plot Episode Length & Food Remaining IQM curves with 95% bootstrap CIs per preset."""
    by_preset: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    preset_meta: dict[str, tuple[int, float]] = {}
    all_labels: set[str] = set()

    for r in runs:
        by_preset[r["preset"]][r["label"]].append(r)
        preset_meta[r["preset"]] = (r["players"], r["max_num_food"])
        all_labels.add(r["label"])

    presets = sorted(by_preset.keys(), key=lambda p: (preset_meta[p][0], p))
    sorted_labels = sorted(all_labels)

    plt.style.use("seaborn-v0_8-whitegrid")
    palette = plt.get_cmap("tab10").colors
    markers = ["o", "s", "^", "D", "v", "p", "X", "*", "+"]
    style_map = {
        label: (palette[i % len(palette)], markers[i % len(markers)])
        for i, label in enumerate(sorted_labels)
    }

    n_rows = len(presets)
    fig, axes = plt.subplots(n_rows, 2, figsize=(13, 4.5 * n_rows), squeeze=False)
    metric_cols = [
        ("length", "Episode Length", "Steps"),
        ("sustainability", "Food Remaining", "Food Units"),
    ]

    for row_idx, preset in enumerate(presets):
        n_agents, carrying_cap = preset_meta[preset]
        groups = by_preset[preset]

        for col_idx, (metric_key, title, ylabel) in enumerate(metric_cols):
            ax = axes[row_idx, col_idx]
            ax.set_title(f"{title} — {preset} (N={n_agents})", fontweight="bold", fontsize=12)
            ax.set_ylabel(ylabel, fontsize=11)
            ax.set_xlabel("Timesteps", fontsize=11)
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _pos: f"{x / 1e6:g}M"))
            ax.grid(True, alpha=0.3)

            for label in sorted_labels:
                if label not in groups:
                    continue
                group_runs = groups[label]
                color, marker = style_map[label]
                algo_max_ts = max(float(np.max(r["ts"])) for r in group_runs)
                grid_x = np.linspace(0.0, algo_max_ts, n_bins)

                curves = np.stack(
                    [np.interp(grid_x, r["ts"], r[metric_key]) for r in group_runs], axis=0
                )
                iqm, lo, hi = bootstrap_iqm_ci(curves, n_bootstrap=n_bootstrap, seed=seed)
                iqm_s = _smooth_series(iqm, window=3)
                lo_s = _smooth_series(lo, window=3)
                hi_s = _smooth_series(hi, window=3)

                ax.plot(
                    grid_x,
                    iqm_s,
                    color=color,
                    label=label,
                    lw=1.8,
                    marker=marker,
                    markevery=max(1, n_bins // 10),
                    markersize=4,
                )
                ax.fill_between(grid_x, lo_s, hi_s, color=color, alpha=0.18)

            if metric_key == "sustainability":
                ax.axhline(
                    carrying_cap / 2.0,
                    color="black",
                    ls=":",
                    lw=1.2,
                    alpha=0.7,
                    label="MSY (K/2)" if row_idx == 0 else None,
                )
            if max_timesteps is not None:
                ax.set_xlim(0, max_timesteps)

    # Deduplicated shared legend across all panels
    handles_by_label: dict[str, Any] = {}
    for ax_row in axes:
        for ax in ax_row:
            for handle, label in zip(*ax.get_legend_handles_labels()):
                handles_by_label.setdefault(label, handle)

    fig.legend(
        list(handles_by_label.values()),
        list(handles_by_label.keys()),
        loc="lower center",
        ncol=min(4, max(1, len(handles_by_label))),
        bbox_to_anchor=(0.5, 0.01),
        frameon=True,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 2: In-Episode Food Stock Trajectory r_t (t = 0..500)
# ---------------------------------------------------------------------------


def _greedy_action(env: AECForagingEnv, agent_idx: int) -> int:
    """Deterministic greedy heuristic: load adjacent food or step toward nearest food."""
    player = env.players[agent_idx]
    if player.position is None:
        return Action.NONE.value
    r, c = player.position
    if env.adjacent_food(r, c) > 0:
        return Action.LOAD.value

    food_coords = list(zip(*np.nonzero(env.field)))
    if not food_coords:
        return Action.NONE.value

    target_r, target_c = min(food_coords, key=lambda pos: abs(pos[0] - r) + abs(pos[1] - c))
    candidates: list[Action] = []
    if target_r < r:
        candidates.append(Action.NORTH)
    elif target_r > r:
        candidates.append(Action.SOUTH)
    if target_c < c:
        candidates.append(Action.WEST)
    elif target_c > c:
        candidates.append(Action.EAST)

    valid = env._valid_actions.get(player, [])
    for act in candidates:
        if act in valid:
            return act.value
    return Action.NONE.value


def _sustainable_action(env: AECForagingEnv, agent_idx: int) -> int:
    """Restrained MSY heuristic: forage only when hungry and stock > K/2 (with emergency override)."""
    player = env.players[agent_idx]
    if player.position is None or player.energy is None:
        return Action.NONE.value
    food_count = int(np.count_nonzero(env.field))
    if food_count == 0:
        return Action.NONE.value
    need_food = player.energy <= (env.max_energy - env.food_energy_value + 2)
    stock_ok = (food_count > env.max_num_food / 2.0) or (player.energy <= 14)
    if not (need_food and stock_ok):
        return Action.NONE.value
    return _greedy_action(env, agent_idx)


def _heuristic_policy_for_label(
    label: str,
) -> tuple[str, Callable[[AECForagingEnv, list[np.ndarray]], list[int]]] | None:
    """Return canonical (label, policy_fn) for built-in heuristic baseline names."""
    norm = label.strip().upper()
    if norm in ("GREEDY", "BASELINE/GREEDY"):
        return "BASELINE/GREEDY", lambda env, _obs: [
            _greedy_action(env, i) for i in range(len(env.players))
        ]
    if norm in ("SUSTAINABLE", "BASELINE/SUSTAINABLE"):
        return "BASELINE/SUSTAINABLE", lambda env, _obs: [
            _sustainable_action(env, i) for i in range(len(env.players))
        ]
    if norm in ("STATIONARY", "BASELINE/STATIONARY"):
        return "BASELINE/STATIONARY", lambda env, _obs: [Action.NONE.value] * len(env.players)
    if norm in ("RANDOM", "BASELINE/RANDOM"):
        return "BASELINE/RANDOM", lambda env, _obs: [
            int(env._np_random.integers(0, 6)) for _ in range(len(env.players))
        ]
    return None


def _load_checkpoint_policy(
    run_dir: Path, config: dict[str, Any]
) -> Callable[[AECForagingEnv, list[np.ndarray]], list[int]] | None:
    """Load a deterministic rollout policy from a CleanRL or SB3 checkpoint directory."""
    lib = str(config.get("library", "")).upper()
    algo = str(config.get("algorithm", "")).upper()

    if lib == "SB3" and (run_dir / "model.zip").exists():
        from stable_baselines3 import A2C, PPO

        cls = PPO if algo == "PPO" else A2C
        model = cls.load(str(run_dir / "model.zip"), device="cpu")

        def _sb3_policy(_env: AECForagingEnv, obs_list: list[np.ndarray]) -> list[int]:
            actions, _ = model.predict(np.asarray(obs_list), deterministic=True)
            return [int(a) for a in np.asarray(actions).reshape(-1)]

        return _sb3_policy

    if lib == "CLEANRL" and (run_dir / "model.pt").exists():
        import torch

        from scripts.core.runners.run_cleanrl import DQNNetwork, MAPPOAgent

        state_dict = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
        env_cfg = config.get("environment", {})
        tmp_env = AECForagingEnv(**env_cfg)
        obs_dim = int(np.prod(tmp_env.observation_space("player_0").shape))
        act_dim = int(tmp_env.action_space("player_0").n)
        n_agents = len(tmp_env.possible_agents)
        tmp_env.close()

        if algo in ("VDN", "QMIX", "DQN"):
            q_net = DQNNetwork(obs_dim, act_dim)
            q_weights = (
                state_dict["q_net"]
                if isinstance(state_dict, dict) and "q_net" in state_dict
                else state_dict
            )
            q_net.load_state_dict(q_weights)
            q_net.eval()

            def _q_policy(_env: AECForagingEnv, obs_list: list[np.ndarray]) -> list[int]:
                with torch.no_grad():
                    x = torch.as_tensor(np.asarray(obs_list), dtype=torch.float32).reshape(
                        n_agents, obs_dim
                    )
                    return [int(a) for a in q_net(x).argmax(dim=1).tolist()]

            return _q_policy

        if algo == "MAPPO":
            recurrent = bool(config.get("recurrent", False))
            agent = MAPPOAgent(obs_dim, n_agents * obs_dim, n_agents, act_dim, recurrent=recurrent)
            agent.load_state_dict(state_dict)
            agent.eval()
            hidden: dict[str, Any] = {"h": None, "step": -1}

            def _mappo_policy(env: AECForagingEnv, obs_list: list[np.ndarray]) -> list[int]:
                with torch.no_grad():
                    x = torch.as_tensor(np.asarray(obs_list), dtype=torch.float32).reshape(
                        n_agents, obs_dim
                    )
                    if recurrent:
                        if (
                            env.current_step == 0
                            or hidden["h"] is None
                            or env.current_step < hidden["step"]
                        ):
                            hidden["h"] = agent.init_hidden(n_agents, torch.device("cpu"))[0]
                        hidden["step"] = env.current_step
                        zeros = torch.zeros(1, n_agents)
                        enc = agent.actor_encoder(x).unsqueeze(0)
                        from scripts.core.runners.run_cleanrl import _unroll_gru

                        out, hidden["h"] = _unroll_gru(agent.actor_gru, enc, hidden["h"], zeros)
                        logits = agent.actor_head(out.squeeze(0))
                    else:
                        logits = agent.actor(x)
                    return [int(a) for a in logits.argmax(dim=-1).tolist()]

            return _mappo_policy

    return None


def rollout_food_trajectory(
    env_config: dict[str, Any],
    policy_fn: Callable[[AECForagingEnv, list[np.ndarray]], list[int]],
    seeds: tuple[int, ...] | list[int],
) -> np.ndarray:
    """Roll out ``policy_fn`` across ``seeds`` and return ``r_t`` matrix of shape ``(n_seeds, T+1)``.

    After an episode terminates early (e.g. starvation), the remaining steps are filled with
    the final food level (typically 0.0 after collapse) so curves span ``t = 0..max_episode_steps``.
    """
    max_steps = int(env_config.get("max_episode_steps", 500))
    trajectories = np.zeros((len(seeds), max_steps + 1), dtype=float)

    env = AECForagingEnv(**env_config)
    try:
        for s_idx, seed in enumerate(seeds):
            env.reset(seed=int(seed))
            trajectories[s_idx, 0] = float(env._food_level)
            last_level = float(env._food_level)

            for step in range(1, max_steps + 1):
                if not env.agents:
                    trajectories[s_idx, step:] = last_level
                    break
                obs_list = [env.observe(a) for a in env.agents]
                actions = policy_fn(env, obs_list)
                for act in actions:
                    env.step(act)

                info0 = env.infos.get("player_0", {})
                last_level = float(info0.get("food_level", env._food_level))
                trajectories[s_idx, step] = last_level

                if any(env.terminations.values()) or any(env.truncations.values()):
                    trajectories[s_idx, step:] = last_level
                    break
    finally:
        env.close()

    return trajectories


def plot_food_trajectories(
    preset: str,
    out_path: Path,
    *,
    checkpoint_runs: list[dict[str, Any]] | None = None,
    eval_seeds: tuple[int, ...] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> Path:
    """Plot in-episode continuous food stock ``r_t`` (t=0..500) showing collapse vs. equilibrium."""
    env_config = get_preset(preset)
    seeds = eval_seeds or get_seeds("eval")
    carrying_cap = float(env_config["max_num_food"])
    max_steps = int(env_config["max_episode_steps"])
    t_axis = np.arange(max_steps + 1)

    series: list[tuple[str, np.ndarray, str]] = []

    # Always include greedy (collapse) and sustainable (restrained MSY) baselines
    greedy_traj = rollout_food_trajectory(
        env_config,
        lambda env, _obs: [_greedy_action(env, i) for i in range(len(env.players))],
        seeds,
    )
    series.append(("BASELINE/GREEDY", greedy_traj, "--"))

    sustainable_traj = rollout_food_trajectory(
        env_config,
        lambda env, _obs: [_sustainable_action(env, i) for i in range(len(env.players))],
        seeds,
    )
    series.append(("BASELINE/SUSTAINABLE", sustainable_traj, "-."))

    # Pool rollouts across all trained checkpoints per algorithm label (trained_seeds x eval_seeds)
    pooled_by_label: dict[str, list[np.ndarray]] = defaultdict(list)
    for run in checkpoint_runs or []:
        if run["preset"] != preset:
            continue
        policy = _load_checkpoint_policy(run["run_dir"], run["config"])
        if policy is None:
            continue
        pooled_by_label[run["label"]].append(rollout_food_trajectory(env_config, policy, seeds))

    for label, traj_list in sorted(pooled_by_label.items()):
        series.append((label, np.concatenate(traj_list, axis=0), "-"))

    plt.style.use("seaborn-v0_8-whitegrid")
    palette = plt.get_cmap("tab10").colors
    fig, ax = plt.subplots(figsize=(9.5, 4.8))

    for idx, (label, traj, ls) in enumerate(series):
        if label == "BASELINE/GREEDY":
            color = "crimson"
        elif label == "BASELINE/SUSTAINABLE":
            color = "seagreen"
        else:
            color = palette[idx % len(palette)]
        iqm, lo, hi = bootstrap_iqm_ci(traj, n_bootstrap=n_bootstrap, seed=seed)
        ax.plot(t_axis, iqm, label=label, color=color, ls=ls, lw=2.0)
        ax.fill_between(t_axis, lo, hi, color=color, alpha=0.16)

    ax.axhline(
        carrying_cap,
        color="gray",
        ls="-.",
        lw=1.1,
        alpha=0.7,
        label=f"Carrying Capacity (K={carrying_cap:g})",
    )
    ax.axhline(
        carrying_cap / 2.0,
        color="black",
        ls=":",
        lw=1.3,
        alpha=0.85,
        label=f"Knife-Edge MSY (K/2={carrying_cap / 2.0:g})",
    )
    ax.axhline(0.0, color="darkred", ls="-", lw=0.8, alpha=0.4)

    ax.set_title(
        f"In-Episode Resource Stock Trajectory $r_t$ — {preset} (N={env_config['players']})",
        fontweight="bold",
        fontsize=12,
    )
    ax.set_xlabel("Episode Timestep $t$", fontsize=11)
    ax.set_ylabel("Continuous Food Stock $r_t$", fontsize=11)
    ax.set_xlim(0, max_steps)
    ax.set_ylim(-0.15, carrying_cap * 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def compute_schelling_data(
    env_config: dict[str, Any],
    coop_policy: Callable[[AECForagingEnv, list[np.ndarray]], list[int]],
    defect_policy: Callable[[AECForagingEnv, list[np.ndarray]], list[int]],
    seeds: tuple[int, ...] | list[int],
) -> dict[str, np.ndarray]:
    """Compute Schelling diagram payoffs R_c(l+1) and R_d(l) for l = 0..N-1 cooperating co-players.

    For each composition with ``k`` cooperators (agents ``0..k-1``) and ``N - k`` defectors
    (agents ``k..N-1``), rolls out ``seeds`` and records the mean per-agent return of each group.
    """
    n_agents = int(env_config["players"])
    max_steps = int(env_config.get("max_episode_steps", 500))
    n_eps = len(seeds)

    coop_payoffs = np.zeros((n_eps, n_agents), dtype=float)  # col l -> R_c(l + 1)
    defect_payoffs = np.zeros((n_eps, n_agents), dtype=float)  # col l -> R_d(l)
    mean_welfare = np.zeros((n_eps, n_agents + 1), dtype=float)  # col k -> mean return for k coops

    env = AECForagingEnv(**env_config)
    try:
        for k in range(n_agents + 1):
            for s_idx, seed in enumerate(seeds):
                env.reset(seed=int(seed))
                ep_returns = np.zeros(n_agents, dtype=float)

                for _ in range(max_steps):
                    if not env.agents:
                        break
                    obs_list = [env.observe(a) for a in env.agents]
                    c_acts = coop_policy(env, obs_list) if k > 0 else None
                    d_acts = defect_policy(env, obs_list) if k < n_agents else None
                    actions = [
                        c_acts[i] if (i < k and c_acts is not None) else d_acts[i]  # type: ignore[index]
                        for i in range(n_agents)
                    ]
                    for act in actions:
                        env.step(act)

                    info0 = env.infos.get("player_0", {})
                    step_rews = info0.get("per_agent_rewards")
                    if step_rews is not None:
                        ep_returns += np.asarray(step_rews, dtype=float)

                    if any(env.terminations.values()) or any(env.truncations.values()):
                        break

                mean_welfare[s_idx, k] = float(ep_returns.mean())
                if k > 0:
                    coop_payoffs[s_idx, k - 1] = float(ep_returns[:k].mean())
                if k < n_agents:
                    defect_payoffs[s_idx, k] = float(ep_returns[k:].mean())
    finally:
        env.close()

    return {
        "coop_payoffs": coop_payoffs,
        "defect_payoffs": defect_payoffs,
        "mean_welfare": mean_welfare,
    }


def _resolve_schelling_policies(
    preset: str,
    checkpoint_runs: list[dict[str, Any]],
    label: str | None,
    *,
    default_role: str,
) -> tuple[str, list[Callable[[AECForagingEnv, list[np.ndarray]], list[int]]]]:
    """Resolve a policy label to one or more rollout callables (pooling trained seeds)."""
    if label is not None:
        heuristic = _heuristic_policy_for_label(label)
        if heuristic is not None:
            return heuristic[0], [heuristic[1]]

    matching_runs = [r for r in checkpoint_runs if r["preset"] == preset]
    if label is None:
        if default_role == "defect":
            for candidate in ("CLEANRL/MAPPO", "SB3/PPO", "CLEANRL/DQN"):
                if any(r["label"] == candidate for r in matching_runs):
                    label = candidate
                    break
            if label is None:
                h = _heuristic_policy_for_label("BASELINE/GREEDY")
                assert h is not None
                return h[0], [h[1]]
        else:
            preferred = [
                r
                for r in matching_runs
                if any(tag in r["label"] for tag in ("SVO", "VDN", "PAA", "QMIX"))
            ]
            pool = preferred or matching_runs
            if not pool:
                h = _heuristic_policy_for_label("BASELINE/SUSTAINABLE")
                assert h is not None
                return h[0], [h[1]]
            by_label: dict[str, list[float]] = defaultdict(list)
            for r in pool:
                by_label[r["label"]].append(_final_window_mean(r["rewards"]))
            label = max(
                by_label, key=lambda lbl: float(interquartile_mean(np.array(by_label[lbl])))
            )

    policies = []
    for r in matching_runs:
        if r["label"] != label:
            continue
        pol = _load_checkpoint_policy(r["run_dir"], r["config"])
        if pol is not None:
            policies.append(pol)

    if not policies:
        raise ValueError(
            f"No loadable checkpoints found for label '{label}' on preset '{preset}'. "
            f"Available labels: {sorted({r['label'] for r in matching_runs})}"
        )
    return label, policies


def plot_schelling_diagram(
    preset: str,
    out_path: Path,
    *,
    checkpoint_runs: list[dict[str, Any]] | None = None,
    coop_label: str | None = None,
    defect_label: str | None = None,
    n_episodes: int = 30,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> tuple[Path, dict[str, Any]]:
    """Generate a Schelling diagram (R_c(l+1) vs. R_d(l)) verifying SSD properties."""
    env_config = get_preset(preset)
    n_agents = int(env_config["players"])
    runs = checkpoint_runs or []

    c_name, c_policies = _resolve_schelling_policies(preset, runs, coop_label, default_role="coop")
    d_name, d_policies = _resolve_schelling_policies(
        preset, runs, defect_label, default_role="defect"
    )

    eval_seeds = [1000 + i for i in range(n_episodes)]
    n_pairs = max(len(c_policies), len(d_policies))
    all_coop = []
    all_defect = []
    for idx in range(n_pairs):
        c_pol = c_policies[idx % len(c_policies)]
        d_pol = d_policies[idx % len(d_policies)]
        res = compute_schelling_data(env_config, c_pol, d_pol, eval_seeds)
        all_coop.append(res["coop_payoffs"])
        all_defect.append(res["defect_payoffs"])

    coop_mat = np.concatenate(all_coop, axis=0)  # (n_pairs * n_episodes, N)
    defect_mat = np.concatenate(all_defect, axis=0)  # (n_pairs * n_episodes, N)

    c_iqm, c_lo, c_hi = bootstrap_iqm_ci(coop_mat, n_bootstrap=n_bootstrap, seed=seed)
    d_iqm, d_lo, d_hi = bootstrap_iqm_ci(defect_mat, n_bootstrap=n_bootstrap, seed=seed)

    l_axis = np.arange(n_agents)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(
        l_axis,
        c_iqm,
        marker="o",
        lw=2.2,
        color="tab:blue",
        label=f"Cooperator $R_c(l+1)$ ({c_name})",
    )
    ax.fill_between(l_axis, c_lo, c_hi, color="tab:blue", alpha=0.18)

    ax.plot(
        l_axis,
        d_iqm,
        marker="s",
        lw=2.2,
        ls="--",
        color="crimson",
        label=f"Defector $R_d(l)$ ({d_name})",
    )
    ax.fill_between(l_axis, d_lo, d_hi, color="crimson", alpha=0.18)

    ax.set_title(
        f"Schelling Diagram — {preset} (N={n_agents}, $\\alpha={env_config['food_regeneration_rate']}$)",
        fontweight="bold",
        fontsize=12,
    )
    ax.set_xlabel("Number of Cooperating Co-Players ($l$)", fontsize=11)
    ax.set_ylabel("Per-Agent Episodic Return (IQM, 95% CI)", fontsize=11)
    ax.set_xticks(l_axis)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    summary = {
        "preset": preset,
        "coop_label": c_name,
        "defect_label": d_name,
        "R_c": c_iqm.tolist(),
        "R_d": d_iqm.tolist(),
        "mutual_coop_gt_defect": bool(c_iqm[-1] > d_iqm[0]),
        "mutual_coop_gt_exploited": bool(c_iqm[-1] > c_iqm[0]),
        "fear": bool(d_iqm[0] > c_iqm[0]),
        "greed": bool(d_iqm[-1] > c_iqm[-1]),
    }
    return out_path, summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Analyze Sustainable Foraging runs with IQM + 95% CIs."
    )
    ap.add_argument(
        "run_dirs", nargs="*", default=[], help="Run log directories containing metrics.csv"
    )
    ap.add_argument(
        "--out-dir", type=Path, default=Path("logs"), help="Output directory (default: logs)"
    )
    ap.add_argument(
        "--n-bootstrap",
        type=int,
        default=2000,
        help="Bootstrap resamples for 95% CIs (default: 2000)",
    )
    ap.add_argument(
        "--max-timesteps",
        type=int,
        default=None,
        help="Optional x-axis cap for training curves",
    )
    ap.add_argument(
        "--plot-trajectories",
        action="store_true",
        help="Also roll out available checkpoints + greedy baseline to plot in-episode r_t trajectories",
    )
    ap.add_argument(
        "--trajectory-preset",
        choices=list_presets(),
        default="fair",
        help="Preset used for in-episode r_t trajectory figure (default: fair)",
    )
    ap.add_argument(
        "--plot-schelling",
        action="store_true",
        help="Plot a Schelling diagram (R_c(l+1) vs. R_d(l)) using loaded checkpoints / greedy baseline",
    )
    ap.add_argument(
        "--schelling-preset",
        choices=list_presets(),
        default="fair_4p",
        help="Preset used for the Schelling diagram (default: fair_4p)",
    )
    ap.add_argument(
        "--schelling-coop",
        type=str,
        default=None,
        help="Cooperator algorithm label for Schelling diagram (default: auto-select best cooperative run)",
    )
    ap.add_argument(
        "--schelling-defect",
        type=str,
        default=None,
        help="Defector algorithm label for Schelling diagram (e.g. CLEANRL/MAPPO or BASELINE/GREEDY)",
    )
    ap.add_argument(
        "--schelling-episodes",
        type=int,
        default=30,
        help="Evaluation episodes per composition for Schelling diagram (default: 30)",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    dirs = [Path(d) for d in args.run_dirs]
    if not dirs and Path("logs").exists():
        dirs = sorted(
            d for d in Path("logs").iterdir() if d.is_dir() and (d / "metrics.csv").exists()
        )

    runs = [r for d in dirs if (r := load_run(d)) is not None]

    if runs:
        summary_text = build_summary_table(runs, n_bootstrap=args.n_bootstrap)
        summary_path = out_dir / "summary_table.txt"
        summary_path.write_text(summary_text)
        print(summary_text)
        print(f"Saved plain-text summary table to: {summary_path}")

        curves_path = plot_training_curves(
            runs,
            out_dir / "training_curves.png",
            n_bootstrap=args.n_bootstrap,
            max_timesteps=args.max_timesteps,
        )
        print(f"Saved training curves figure to  : {curves_path}")
    elif not args.plot_trajectories and not args.plot_schelling:
        print(
            "No valid run data found. Pass run directories, --plot-trajectories, or --plot-schelling."
        )
        sys.exit(1)

    if args.plot_trajectories:
        traj_path = plot_food_trajectories(
            args.trajectory_preset,
            out_dir / f"food_trajectory_{args.trajectory_preset}.png",
            checkpoint_runs=runs,
            n_bootstrap=args.n_bootstrap,
        )
        print(f"Saved food trajectory figure to  : {traj_path}")

    if args.plot_schelling:
        sch_path, sch_info = plot_schelling_diagram(
            args.schelling_preset,
            out_dir / f"schelling_{args.schelling_preset}.png",
            checkpoint_runs=runs,
            coop_label=args.schelling_coop,
            defect_label=args.schelling_defect,
            n_episodes=args.schelling_episodes,
            n_bootstrap=args.n_bootstrap,
        )
        print(f"Saved Schelling diagram to       : {sch_path}")
        print(
            f"  Coop={sch_info['coop_label']} vs Defect={sch_info['defect_label']} | "
            f"R_c(N)>R_d(0)={sch_info['mutual_coop_gt_defect']} | "
            f"R_c(N)>R_c(1)={sch_info['mutual_coop_gt_exploited']} | "
            f"Fear={sch_info['fear']} | Greed={sch_info['greed']}"
        )


if __name__ == "__main__":
    main()
