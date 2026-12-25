# Sustainable Benchmark Protocol

This project uses a fixed benchmark protocol for fair algorithm comparisons.

## Benchmark Identity

- Name: `sustainable_v2`
- Presets: `easy`, `fair`, `fair_4p`, `hard`
- Source of truth: `sustainable_foraging/foraging/sustainable_benchmark.py`

## Critical Alpha Threshold

Each preset's replenishment rate (α) is computed from the **SFP logistic growth sustainability condition**:

```
α_critical = 1 + (4 · N · d · c) / (K · food_energy_value)
```

| Symbol | Meaning |
|--------|---------|
| N | Number of agents |
| d | `energy_depletion_rate` (base drain; moving incurs +d) |
| c | Cost multiplier (1=still, 2=always moving) |
| K | `max_num_food` (carrying capacity, 2N for `fair`/`fair_4p`) |

Foraging reward uses **capped linear absorbed energy gain** `R = (E_after - E_before) / E ∈ [0, 1]`, giving zero reward when full (`E = E_max`) without inducing low-energy brinkmanship.

## Fixed Environment Presets

| Preset | α | c | N | d | K | E | E_max | Steps |
|--------|--------|-----|---|---|---|----|-------|-------|
| `easy` | 1.1467 | 2.2 | 2 | 1 | 6 | 20 | 60 | 500 |
| `fair` | 1.2000 | 2.0 | 2 | 1 | 4 | 20 | 50 | 500 |
| `fair_4p` | 1.2000 | 2.0 | 4 | 1 | 8 | 20 | 50 | 500 |
| `hard` | 1.1875 | 1.5 | 2 | 1 | 4 | 16 | 50 | 500 |

## Fixed Training Defaults

- `total_timesteps=200000`
- `learning_rate=0.001`
- `num_envs=8`
- `batch_size=2048`
- `eval_episodes=20`

These defaults are set in `BENCHMARK_TRAINING_DEFAULTS` and used by `scripts/train.py`.

## Fixed Seed Splits

- Train seeds: `11, 22, 33, 44, 55`
- Eval seeds: `101, 202, 303, 404, 505`

These are defined in `BENCHMARK_SEEDS`.

## Reproducibility Rules

- Do not change preset parameters between algorithm runs.
- Do not change timesteps, batch size, or seed split for direct comparisons.
- Always keep `logs/<run>/config.json` and compare runs with the same preset.

## Useful Commands

- Show CLI options and available presets/algorithms:
  - `python -m scripts.train --help`
- Train PPO with fixed defaults on the `fair` preset:
  - `python -m scripts.train --library sb3 --algorithm ppo --preset fair`
- Train QMIX with CleanRL on the `fair` preset:
  - `python -m scripts.train --library cleanrl --algorithm qmix --preset fair`
