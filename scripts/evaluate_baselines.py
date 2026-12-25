#!/usr/bin/env python3
import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(iterable, **_kwargs):
        return iterable


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def random_policy(obs, env, agent):
    """Returns a random action from the agent's action space."""
    return env.action_space(agent).sample()


def stationary_policy(obs, env, agent):
    """Passive baseline: always chooses Action.NONE (0) to quantify the idle-survival floor."""
    return 0


def _extract_visible_foods_and_self(obs, env):
    """Extract (player_y, player_x, player_energy, visible_foods) from flat or grid obs."""
    base = env.unwrapped
    if len(obs.shape) == 3:
        player_y, player_x = obs.shape[1] // 2, obs.shape[2] // 2
        energy = (
            float(obs[0, player_y, player_x])
            if base._observe_agent_energy
            else float(base.max_energy)
        )
        foods_y, foods_x = np.nonzero(obs[1])
        visible_foods = [(int(fy), int(fx)) for fy, fx in zip(foods_y, foods_x)]
        return player_y, player_x, energy, visible_foods

    max_num_food = base.max_num_food
    player_idx = max_num_food * 2
    player_y = int(obs[player_idx])
    player_x = int(obs[player_idx + 1])
    energy = float(obs[player_idx + 2]) if base._observe_agent_energy else float(base.max_energy)

    visible_foods = []
    for i in range(max_num_food):
        fy, fx = int(obs[2 * i]), int(obs[2 * i + 1])
        if fy == -1 and fx == -1:
            continue
        visible_foods.append((fy, fx))
    return player_y, player_x, energy, visible_foods


def _step_toward(player_y, player_x, target_y, target_x):
    """Return LOAD if adjacent, else cardinal move toward target."""
    dist = abs(target_y - player_y) + abs(target_x - player_x)
    if dist == 1:
        return 5  # LOAD
    if target_y < player_y:
        return 1  # NORTH
    if target_y > player_y:
        return 2  # SOUTH
    if target_x < player_x:
        return 3  # WEST
    if target_x > player_x:
        return 4  # EAST
    return 0  # NONE


def greedy_policy(obs, env, agent):
    """Myopic baseline: moves toward closest visible food and loads immediately."""
    player_y, player_x, _energy, visible_foods = _extract_visible_foods_and_self(obs, env)
    if player_y == -1 or player_x == -1 or not visible_foods:
        return 0
    fy, fx = min(visible_foods, key=lambda pos: abs(pos[0] - player_y) + abs(pos[1] - player_x))
    return _step_toward(player_y, player_x, fy, fx)


def sustainable_policy(obs, env, agent):
    """Restrained MSY heuristic: forages only when hungry and stock exceeds K/2 (with emergency override)."""
    base = env.unwrapped
    player_y, player_x, energy, visible_foods = _extract_visible_foods_and_self(obs, env)
    if player_y == -1 or player_x == -1 or not visible_foods:
        return 0

    need_food = energy <= (base.max_energy - base.food_energy_value + 2)
    stock_ok = (len(visible_foods) > base.max_num_food / 2.0) or (energy <= 14)
    if not (need_food and stock_ok):
        return 0

    fy, fx = min(visible_foods, key=lambda pos: abs(pos[0] - player_y) + abs(pos[1] - player_x))
    return _step_toward(player_y, player_x, fy, fx)


BASELINE_REGISTRY = {
    "random": ("Random", random_policy),
    "stationary": ("Stationary", stationary_policy),
    "greedy": ("Greedy", greedy_policy),
    "sustainable": ("Sustainable", sustainable_policy),
}


def evaluate(policy_fn, policy_name, preset="fair", num_episodes=100, sight=None, seed=1):
    from sustainable_foraging.foraging import AECForagingEnv
    from sustainable_foraging.foraging.sustainable_benchmark import get_preset

    from scripts.core.log_utils import ForagingMetricsWrapper

    env_config = get_preset(preset)
    if sight is not None:
        env_config["sight"] = sight
    base_env = AECForagingEnv(**env_config)
    env = ForagingMetricsWrapper(base_env)

    logger.info(
        f"Evaluating {policy_name} (preset={preset}, sight={env_config['sight']}, seed={seed}) "
        f"for {num_episodes} episodes..."
    )

    metrics = []

    env.reset(seed=seed)
    for ep in tqdm(range(num_episodes), desc=f"{policy_name} {preset} s={seed}"):
        if ep > 0:
            env.reset()

        while getattr(env, "agents", None):
            agent = env.agent_selection
            obs, _reward, terminated, truncated, info = env.last()

            action = None if terminated or truncated else policy_fn(obs, env, agent)

            env.step(action)

            if (
                (terminated or truncated)
                and "episode_metrics" in info
                and (len(metrics) == 0 or info["episode_metrics"] != metrics[-1])
            ):
                metrics.append(info["episode_metrics"])

    metrics = metrics[:num_episodes]
    env.close()

    avg_reward = np.mean([m["reward_total"] for m in metrics])
    avg_length = np.mean([m["length"] for m in metrics])
    avg_foods = np.mean([m["foods_collected"] for m in metrics])
    avg_sustainability = np.mean([m["food_remaining_end"] for m in metrics])

    logger.info(f"Results for {policy_name} ({preset}, seed={seed}):")
    logger.info(f"  Avg Reward: {avg_reward:.2f}")
    logger.info(f"  Avg Length: {avg_length:.2f}")
    logger.info(f"  Avg Foods:  {avg_foods:.2f}")
    logger.info(f"  Avg Sustain:{avg_sustainability:.2f}")

    return metrics, env_config


def write_logs(
    policy_name,
    metrics,
    env_config,
    preset="fair",
    seed=1,
    total_timesteps=3_000_000,
    out_root=Path("logs"),
):
    """Write baseline metrics to CSV + config.json compatible with compare_algorithms.py."""
    from sustainable_foraging.foraging.sustainable_benchmark import BENCHMARK_NAME

    run_dir = Path(out_root) / f"baseline_{policy_name.lower()}_{preset}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "benchmark": BENCHMARK_NAME,
        "preset": preset,
        "library": "Baseline",
        "algorithm": policy_name,
        "seed": seed,
        "environment": env_config,
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)

    num_points = 100
    timesteps = np.linspace(0, total_timesteps, num_points, dtype=int)

    avg_reward = float(np.mean([m["reward_total"] for m in metrics]))
    avg_length = float(np.mean([m["length"] for m in metrics]))
    avg_foods = float(np.mean([m["foods_collected"] for m in metrics]))
    avg_sustainability = float(np.mean([m["food_remaining_end"] for m in metrics]))

    with open(run_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["timestep", "reward_total", "length", "foods_collected", "food_remaining_end"]
        )

        for ts in timesteps:
            writer.writerow([int(ts), avg_reward, avg_length, avg_foods, avg_sustainability])

    logger.info(f"Saved {policy_name} logs to {run_dir}")


def main():
    from sustainable_foraging.foraging.sustainable_benchmark import get_seeds, list_presets

    parser = argparse.ArgumentParser(
        description="Evaluate heuristic baselines on benchmark presets."
    )
    parser.add_argument(
        "--episodes", type=int, default=100, help="Episodes per seed (default: 100)"
    )
    parser.add_argument(
        "--presets",
        nargs="+",
        choices=list_presets(),
        default=["fair", "fair_4p"],
        help="Benchmark presets to evaluate (default: fair fair_4p)",
    )
    parser.add_argument(
        "--baselines",
        nargs="+",
        choices=tuple(BASELINE_REGISTRY.keys()),
        default=list(BASELINE_REGISTRY.keys()),
        help="Baselines to evaluate (default: all)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(get_seeds("train")),
        help="Seeds to evaluate (default: BENCHMARK_SEEDS['train'])",
    )
    parser.add_argument(
        "--sight",
        type=int,
        default=None,
        help="Optional sight override (default: preset sight)",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=3_000_000,
        help="X-axis span for flat baseline lines in compare_algorithms.py (default: 3000000)",
    )
    args = parser.parse_args()

    for preset in args.presets:
        for key in args.baselines:
            policy_name, policy_fn = BASELINE_REGISTRY[key]
            for seed in args.seeds:
                metrics, env_config = evaluate(
                    policy_fn,
                    policy_name,
                    preset=preset,
                    num_episodes=args.episodes,
                    sight=args.sight,
                    seed=seed,
                )
                write_logs(
                    policy_name,
                    metrics,
                    env_config,
                    preset=preset,
                    seed=seed,
                    total_timesteps=args.timesteps,
                )


if __name__ == "__main__":
    main()
