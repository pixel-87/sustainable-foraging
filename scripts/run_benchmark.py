#!/usr/bin/env python3
"""Multi-seed benchmark orchestrator for Sustainable Foraging experiments.

Delegates every run to ``scripts/train.py`` so CLI flags, logging, and configs
stay consistent across all libraries and variants.

Modes:
  - ``sweep`` : 1-seed PAA beta sweep on ``fair`` (--recurrent --num-steps 512, beta in {0.5, 1.0, 5.0})
  - ``core``  : 5-seed core matrix across ``fair`` (N=2) and ``fair_4p`` (N=4)
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from sustainable_foraging.foraging.sustainable_benchmark import get_seeds, list_presets

DEFAULT_CORE_PRESETS = ("fair", "fair_4p")
DEFAULT_SWEEP_BETAS = (0.0, 0.1, 0.5, 1.0)
DEFAULT_SWEEP_SEED = 99
ALL_CORE_VARIANTS = ("ppo", "mappo", "dqn", "vdn", "qmix", "svo", "paa")


@dataclass(frozen=True)
class RunSpec:
    name: str
    preset: str
    seed: int
    train_args: tuple[str, ...]


def _build_variant_specs(
    *,
    preset: str,
    seed: int,
    timesteps: int,
    num_envs: int,
    num_cpus: int,
    adalign_beta: float,
    svo_angle: float,
    variants: tuple[str, ...],
) -> list[RunSpec]:
    common = (
        "--preset",
        preset,
        "--timesteps",
        str(timesteps),
        "--num-envs",
        str(num_envs),
        "--num-cpus",
        str(num_cpus),
        "--seed",
        str(seed),
    )

    beta_tag = str(adalign_beta).replace(".", "p")
    svo_tag = str(int(svo_angle) if float(svo_angle).is_integer() else svo_angle).replace(".", "p")

    ppo_hparams = ("--lr", "0.0003", "--ent-coef", "0.001")
    vd_hparams = (
        "--lr",
        "0.0001",
        "--exploration-fraction",
        "0.5",
        "--target-network-frequency",
        "1",
        "--tau",
        "0.01",
    )

    registry: dict[str, tuple[str, tuple[str, ...]]] = {
        "ppo": (
            f"sb3_ppo_{preset}_seed{seed}",
            ("--library", "sb3", "--algorithm", "ppo", *ppo_hparams),
        ),
        "mappo": (
            f"cleanrl_mappo_{preset}_seed{seed}",
            ("--library", "cleanrl", "--algorithm", "mappo", *ppo_hparams),
        ),
        "dqn": (
            f"cleanrl_dqn_{preset}_seed{seed}",
            (
                "--library",
                "cleanrl",
                "--algorithm",
                "dqn",
                "--lr",
                "0.0003",
                "--exploration-fraction",
                "0.5",
                "--target-network-frequency",
                "200",
                "--tau",
                "1.0",
            ),
        ),
        "vdn": (
            f"cleanrl_vdn_{preset}_seed{seed}",
            ("--library", "cleanrl", "--algorithm", "vdn", *vd_hparams),
        ),
        "qmix": (
            f"cleanrl_qmix_{preset}_seed{seed}",
            ("--library", "cleanrl", "--algorithm", "qmix", *vd_hparams),
        ),
        "svo": (
            f"cleanrl_mappo_svo{svo_tag}_{preset}_seed{seed}",
            (
                "--library",
                "cleanrl",
                "--algorithm",
                "mappo",
                *ppo_hparams,
                "--svo-angle",
                str(svo_angle),
            ),
        ),
        "paa": (
            f"cleanrl_mappo_paa{beta_tag}_gru_{preset}_seed{seed}",
            (
                "--library",
                "cleanrl",
                "--algorithm",
                "mappo",
                *ppo_hparams,
                "--recurrent",
                "--adalign-beta",
                str(adalign_beta),
                "--num-steps",
                "512",
            ),
        ),
    }

    specs: list[RunSpec] = []
    for variant in variants:
        if variant not in registry:
            raise ValueError(f"Unknown variant '{variant}'. Choose from: {ALL_CORE_VARIANTS}")
        run_name, extra = registry[variant]
        specs.append(
            RunSpec(
                name=run_name,
                preset=preset,
                seed=seed,
                train_args=(*extra, *common, "--name", run_name),
            )
        )
    return specs


def build_benchmark_plan(args: argparse.Namespace) -> list[RunSpec]:
    """Construct the ordered list of training runs for the chosen benchmark mode."""
    train_seeds = get_seeds("train")
    specs: list[RunSpec] = []

    if args.mode == "sweep":
        presets = tuple(args.presets) if args.presets else ("fair",)
        seeds = tuple(args.seeds) if args.seeds else (DEFAULT_SWEEP_SEED,)
        betas = tuple(args.betas) if args.betas else DEFAULT_SWEEP_BETAS
        for preset in presets:
            for seed in seeds:
                for beta in betas:
                    specs.extend(
                        _build_variant_specs(
                            preset=preset,
                            seed=seed,
                            timesteps=args.timesteps,
                            num_envs=args.num_envs,
                            num_cpus=args.num_cpus,
                            adalign_beta=beta,
                            svo_angle=args.svo_angle,
                            variants=("paa",),
                        )
                    )
        return specs

    presets = tuple(args.presets) if args.presets else DEFAULT_CORE_PRESETS
    seeds = tuple(args.seeds) if args.seeds else train_seeds
    variants = tuple(args.variants) if args.variants else ALL_CORE_VARIANTS

    for preset in presets:
        for variant in variants:
            for seed in seeds:
                specs.extend(
                    _build_variant_specs(
                        preset=preset,
                        seed=seed,
                        timesteps=args.timesteps,
                        num_envs=args.num_envs,
                        num_cpus=args.num_cpus,
                        adalign_beta=args.adalign_beta,
                        svo_angle=args.svo_angle,
                        variants=(variant,),
                    )
                )
    return specs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run multi-seed Sustainable Foraging benchmarks.")
    parser.add_argument(
        "--mode",
        choices=("core", "sweep"),
        default="core",
        help="core = 5-seed matrix on fair & fair_4p; sweep = 1-seed PAA beta sweep (default: core)",
    )
    parser.add_argument(
        "--presets",
        nargs="+",
        choices=list_presets(),
        default=None,
        help="Presets to run (default: fair fair_4p for core, fair for sweep)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Override seeds (default: BENCHMARK_SEEDS['train'] for core, [99] for sweep)",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=ALL_CORE_VARIANTS,
        default=None,
        help=f"Subset of core variants to run (default: all {ALL_CORE_VARIANTS})",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=3_000_000,
        help="Training timesteps per run (default: 3000000)",
    )
    parser.add_argument("--num-envs", type=int, default=4, help="Parallel envs (default: 4)")
    parser.add_argument("--num-cpus", type=int, default=4, help="Worker CPUs (default: 4)")
    parser.add_argument(
        "--adalign-beta",
        type=float,
        default=1.0,
        help="PAA beta value used in core mode (default: 1.0)",
    )
    parser.add_argument(
        "--betas",
        nargs="+",
        type=float,
        default=None,
        help="PAA beta grid used in sweep mode (default: 0.0 0.1 0.5 1.0)",
    )
    parser.add_argument(
        "--svo-angle",
        type=float,
        default=45.0,
        help="SVO angle in degrees for the prosocial baseline (default: 45.0)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip runs that already have logs/<name>/metrics.csv",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing training",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    plan = build_benchmark_plan(args)
    train_script = str(Path(__file__).resolve().parent / "train.py")

    print(f"Benchmark mode: {args.mode} | Planned runs: {len(plan)}")
    for idx, spec in enumerate(plan, start=1):
        metrics_path = Path("logs") / spec.name / "metrics.csv"
        if args.skip_existing and metrics_path.exists():
            print(f"[{idx}/{len(plan)}] SKIP (exists): {spec.name}")
            continue

        cmd = [sys.executable, train_script, *spec.train_args]
        print(f"[{idx}/{len(plan)}] {spec.name}")
        print(f"  $ {shlex.join(cmd)}")
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
