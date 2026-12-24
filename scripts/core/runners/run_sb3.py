from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import A2C, PPO
from stable_baselines3.common.callbacks import BaseCallback
from sustainable_foraging.foraging.sustainable_benchmark import BENCHMARK_NAME

from scripts._bench_utils import MetricsTracker, save_experiment_config
from scripts.core.env_utils import env_overrides_from_args, make_env
from scripts.core.log_utils import extract_episode_metrics

SB3_ALGORITHMS = {
    "PPO": PPO,
    "A2C": A2C,
}


class EpisodeMetricsCallback(BaseCallback):
    """Extracts episode metrics attached to info by ForagingMetricsWrapper."""

    def __init__(self, tracker: MetricsTracker, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._tracker = tracker

    def _on_step(self) -> bool:
        for metrics in extract_episode_metrics(self.locals.get("infos", [])):
            self._tracker.on_episode_end(self.num_timesteps, metrics)

            self.logger.record("episode/reward", metrics["reward_total"])
            self.logger.record("episode/length", metrics["length"])
            self.logger.record("episode/foods_collected", metrics["foods_collected"])
            self.logger.record("episode/count", self._tracker.episode_count)
        return True

    def _on_training_end(self) -> None:
        self._tracker.close()


def run_sb3(args: argparse.Namespace, algorithm: str = "ppo") -> None:
    algo_name = algorithm.upper()
    if algo_name not in SB3_ALGORITHMS:
        raise ValueError(f"Unknown SB3 algorithm: {algo_name}")

    run_name = args.name or f"sb3_{algorithm}_{time.strftime('%Y%m%d_%H%M%S')}"
    log_dir = Path("logs") / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = log_dir / "tb"
    model_path = log_dir / "model"
    csv_path = log_dir / "metrics.csv"

    overrides = env_overrides_from_args(args)
    svo_angle = getattr(args, "svo_angle", None)
    env, env_config = make_env(
        preset=args.preset,
        num_envs=args.num_envs,
        config_overrides=overrides,
        vectorize_for_cleanrl_sb3=True,
        base_class="stable_baselines3",
        num_cpus=args.num_cpus,
        svo_angle=svo_angle,
    )

    save_experiment_config(
        log_dir,
        run_name,
        args.preset,
        algorithm=algo_name,
        library="SB3",
        total_timesteps=args.timesteps,
        env_config=env_config,
        learning_rate=args.lr,
        num_envs=args.num_envs,
        batch_size=args.batch_size,
        gamma=args.gamma,
        seed=args.seed,
        svo_angle=svo_angle,
        policy="MlpPolicy",
    )

    print(f"Run name   : {run_name}")
    print(f"Benchmark  : {BENCHMARK_NAME}")
    print(f"Preset     : {args.preset}")
    print(f"Log dir    : {log_dir}")
    print(f"Timesteps  : {args.timesteps:,}")
    print(f"LR         : {args.lr}")
    print(f"Num Envs   : {args.num_envs}")
    print(f"Batch Size : {args.batch_size}")
    print()

    model_kwargs = {
        "verbose": 1,
        "learning_rate": args.lr,
        "gamma": args.gamma,
        "ent_coef": getattr(args, "ent_coef", 0.0),
        "seed": args.seed,
        "tensorboard_log": str(tb_dir),
    }
    if algo_name == "PPO":
        model_kwargs["batch_size"] = args.batch_size

    model = SB3_ALGORITHMS[algo_name]("MlpPolicy", env, **model_kwargs)

    tracker = MetricsTracker(csv_path)
    callback = EpisodeMetricsCallback(tracker)
    print(f"Starting {algo_name} training...")
    model.learn(total_timesteps=args.timesteps, callback=callback)

    model.save(str(model_path))
    print(f"  Model saved to: {model_path}.zip")

    # Evaluate for 10 full episodes
    eval_episodes = 10
    print(f"\nEvaluating trained model ({eval_episodes} episodes)...")
    env.close()
    eval_env, _ = make_env(
        preset=args.preset,
        num_envs=1,
        config_overrides=overrides,
        vectorize_for_cleanrl_sb3=True,
        base_class="stable_baselines3",
    )

    obs = eval_env.reset()
    eval_rewards: list[float] = []
    max_eval_steps = eval_episodes * env_config.get("max_episode_steps", 500) + 100
    for _ in range(max_eval_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _reward, _done, infos = eval_env.step(action)
        for metrics in extract_episode_metrics(infos):
            eval_rewards.append(float(metrics["reward_total"]))
        if len(eval_rewards) >= eval_episodes:
            break

    if eval_rewards:
        print(f"  Eval episodes  : {len(eval_rewards)}")
        print(f"  Mean reward    : {np.mean(eval_rewards):.4f}")
        print(f"  Std reward     : {np.std(eval_rewards):.4f}")

    eval_env.close()
    print(f"\nDone! Visualize with:  uv run python -m scripts.compare_algorithms logs/{run_name}")
