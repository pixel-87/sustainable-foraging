from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import ray
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.env.wrappers.pettingzoo_env import PettingZooEnv
from ray.tune.registry import register_env
from sustainable_foraging.foraging.sustainable_benchmark import get_preset

from scripts._bench_utils import MetricsTracker, save_experiment_config
from scripts.core.env_utils import env_overrides_from_args, make_env


class BenchmarkCallbacks(DefaultCallbacks):
    """Write numeric episode stats to RLlib's custom metrics for driver-side logging."""

    def on_episode_end(self, *, episode: Any, env_index: int, **kwargs: Any) -> None:
        try:
            last_step_infos = dict(episode.get_infos(indices=-1))
        except Exception:
            all_infos = episode.get_infos()
            if not all_infos:
                return
            last_step_infos = all_infos[-1]

        if not last_step_infos:
            return

        for last_info in last_step_infos.values():
            if isinstance(last_info, dict) and "episode_metrics" in last_info:
                metrics = last_info["episode_metrics"]
                for k, v in metrics.items():
                    if isinstance(v, (int, float)):
                        episode.custom_metrics[k] = float(v)
                break


def env_creator(config: dict[str, Any]) -> PettingZooEnv:
    import supersuit as ss

    env, _ = make_env(
        preset=config.get("preset", "fair"),
        num_envs=1,
        config_overrides=config.get("config_overrides"),
        vectorize_for_cleanrl_sb3=False,
        svo_angle=config.get("svo_angle"),
    )
    env = ss.flatten_v0(env)
    return PettingZooEnv(env)


def run_rllib(args: argparse.Namespace) -> None:
    run_name = args.name or f"rllib_ppo_{time.strftime('%Y%m%d_%H%M%S')}"
    log_dir = Path("logs") / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    tracker = MetricsTracker(log_dir / "metrics.csv")

    overrides = env_overrides_from_args(args)
    svo_angle = getattr(args, "svo_angle", None)
    env_cfg = {"preset": args.preset, "config_overrides": overrides, "svo_angle": svo_angle}

    try:
        ray.init(address="auto", ignore_reinit_error=True)
    except Exception:
        ray.init(ignore_reinit_error=True, num_cpus=os.cpu_count() or 1)

    env_name = "sustainable_foraging"
    register_env(env_name, env_creator)

    dummy_env = env_creator(env_cfg)
    try:
        first_agent = next(iter(dummy_env.get_agent_ids()))
        obs_space = getattr(dummy_env.observation_space, "spaces", {})[first_agent]
        act_space = getattr(dummy_env.action_space, "spaces", {})[first_agent]
    finally:
        dummy_env.close()

    resolved_env_config = {**get_preset(args.preset), **overrides}
    save_experiment_config(
        log_dir,
        run_name,
        args.preset,
        algorithm="PPO",
        library="RLlib",
        total_timesteps=args.timesteps,
        env_config=resolved_env_config,
        learning_rate=args.lr,
        num_envs=args.num_envs,
        batch_size=args.batch_size,
        gamma=args.gamma,
        seed=args.seed,
        svo_angle=svo_angle,
    )

    def policy_mapping_fn(agent_id, *_args, **_kwargs):
        return "shared_policy"

    config = (
        PPOConfig()
        .environment(env_name, env_config=env_cfg)
        .env_runners(num_env_runners=max(1, args.num_envs - 1))
        .training(train_batch_size=args.batch_size, lr=args.lr, gamma=args.gamma)
        .debugging(seed=args.seed)
        .multi_agent(
            policies={"shared_policy": (None, obs_space, act_space, {})},
            policy_mapping_fn=policy_mapping_fn,
        )
        .callbacks(BenchmarkCallbacks)
        .resources(num_gpus=int(os.environ.get("RLLIB_NUM_GPUS", "0")))
    )
    algo = config.build()

    total_steps = 0
    while total_steps < args.timesteps:
        result = algo.train()
        total_steps = int(result.get("timesteps_total", total_steps))
        cm = result.get("custom_metrics", {})

        if cm and "reward_total_mean" in cm:
            stats = {
                "reward_total": cm.get("reward_total_mean", 0),
                "length": cm.get("length_mean", 0),
                "foods_collected": cm.get("foods_collected_mean", 0),
                "cooperative_collections": cm.get("cooperative_collections_mean", 0),
                "solo_collections": cm.get("solo_collections_mean", 0),
                "failed_loads": cm.get("failed_loads_mean", 0),
                "food_remaining_end": cm.get("food_remaining_end_mean", 0),
                "collisions": cm.get("collisions_mean", 0),
                "action_counts": {},
                "agent_rewards": {},
            }
            tracker.on_episode_end(total_steps, stats)

        print(
            f"  Steps: {total_steps:>8,}/{args.timesteps:,} | Reward: {result.get('episode_reward_mean', 0.0):>7.2f}"
        )

    algo.save(str(log_dir / "model"))
    tracker.close()
    ray.shutdown()
