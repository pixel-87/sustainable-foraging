"""Lightweight logic tests for metrics wrapper and CleanRL CTDE abstractions.

Optional script/ML dependencies are skipped cleanly when running inside the minimal
package-only Nix check environment.
"""

from __future__ import annotations

import pytest
from sustainable_foraging.foraging.aecEnvironment import Action, ForagingEnv
from sustainable_foraging.foraging.sustainable_benchmark import get_preset, list_presets


def test_presets_have_consistent_flat_observations():
    for name in list_presets():
        preset = get_preset(name)
        assert preset["grid_observation"] is False


def test_sight_cli_flag_and_env_override():
    bench_utils = pytest.importorskip("scripts._bench_utils")
    env_utils = pytest.importorskip("scripts.core.env_utils")

    parser = bench_utils.get_standard_parser()
    args_default = parser.parse_args([])
    assert args_default.sight is None
    assert env_utils.env_overrides_from_args(args_default) == {}

    args_pomdp = parser.parse_args(["--sight", "2", "--grid-obs"])
    overrides = env_utils.env_overrides_from_args(args_pomdp)
    assert overrides == {"grid_observation": True, "sight": 2}

    env, resolved_cfg = env_utils.make_env(
        preset="fair", config_overrides=overrides, vectorize_for_cleanrl_sb3=False
    )
    try:
        assert resolved_cfg["sight"] == 2
        assert env.unwrapped.sight == 2
        assert env.observation_space("player_0").shape == (3, 5, 5)
    finally:
        env.close()

    with pytest.raises(ValueError, match="--sight"):
        env_utils.env_overrides_from_args(parser.parse_args(["--sight", "0"]))


def test_metrics_wrapper_sums_all_agents_and_emits_once():
    log_utils = pytest.importorskip("scripts.core.log_utils")
    ForagingMetricsWrapper = log_utils.ForagingMetricsWrapper
    extract_episode_metrics = log_utils.extract_episode_metrics

    base = ForagingEnv(
        players=2,
        max_energy=50,
        food_energy_value=10,
        energy_depletion_rate=1,
        max_episode_steps=2,
        field_size=(8, 8),
        max_num_food=1,
    )
    env = ForagingMetricsWrapper(base)
    env.reset(seed=0)

    # Place food adjacent ONLY to player_0 so player_0 earns reward and player_1 gets 0
    base.field[:] = 0
    base.field[4, 4] = 1
    base._food_level = 1.0
    base.players[0].position = (4, 3)
    base.players[1].position = (0, 0)
    base._gen_valid_moves()

    # Step 1: player_0 loads, player_1 does nothing
    env.step(Action.LOAD.value)
    env.step(Action.NONE.value)
    assert "episode_metrics" not in env.infos["player_0"]

    # Step 2: reaches max_episode_steps=2 (truncation)
    env.step(Action.NONE.value)
    env.step(Action.NONE.value)

    assert "episode_metrics" in env.infos["player_0"]
    assert "episode_metrics" not in env.infos["player_1"]
    assert env.infos["player_0"].get("TimeLimit.truncated") is True
    assert "terminal_observation" in env.infos["player_0"]

    extracted = extract_episode_metrics([env.infos["player_0"], env.infos["player_1"]])
    assert len(extracted) == 1
    metrics = extracted[0]
    assert metrics["length"] == 2
    assert metrics["foods_collected"] == 1
    assert metrics["reward_total"] > 0.0
    assert metrics["agent_rewards"]["agent_0"] > 0.0
    assert metrics["agent_rewards"]["agent_1"] == 0.0


def test_cleanrl_ctde_mappo_and_mixers():
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    run_cleanrl = pytest.importorskip("scripts.core.runners.run_cleanrl")

    num_envs, n_agents, obs_dim, act_dim = 2, 3, 10, 6
    state_dim = n_agents * obs_dim
    obs = torch.randn(num_envs * n_agents, obs_dim)

    critic_in = run_cleanrl.build_critic_input(obs, num_envs, n_agents, obs_dim)
    assert critic_in.shape == (num_envs * n_agents, state_dim + n_agents)

    mappo = run_cleanrl.MAPPOAgent(obs_dim, state_dim, n_agents, act_dim)
    action, logprob, entropy, value = mappo.get_action_and_value(obs, critic_in)
    assert action.shape == (num_envs * n_agents,)
    assert logprob.shape == (num_envs * n_agents,)
    assert entropy.shape == (num_envs * n_agents,)
    assert value.shape == (num_envs * n_agents, 1)

    agent_qs = torch.randn(4, n_agents)
    states = torch.randn(4, state_dim)
    for algo in ("vdn", "qmix"):
        mixer = run_cleanrl._make_mixer(algo, n_agents, state_dim)
        q_tot = mixer(agent_qs, states)
        assert q_tot.shape == (4, 1)


def test_svo_cli_flag_shapes_agent_rewards_while_preserving_raw_metrics():
    import math

    bench_utils = pytest.importorskip("scripts._bench_utils")
    env_utils = pytest.importorskip("scripts.core.env_utils")

    parser = bench_utils.get_standard_parser()
    args = parser.parse_args(["--svo-angle", "45"])
    assert args.svo_angle == 45.0

    env, _ = env_utils.make_env(
        preset="fair",
        config_overrides={"max_episode_steps": 1, "max_energy": 50, "food_energy_value": 10},
        vectorize_for_cleanrl_sb3=False,
        svo_angle=args.svo_angle,
    )
    try:
        env.reset(seed=0)
        base = env.unwrapped
        base.field[:] = 0
        base.field[4, 4] = 1
        base._food_level = 1.0
        base.players[0].position = (4, 3)
        base.players[1].position = (0, 0)
        base._gen_valid_moves()

        _, rewards, _, truncs, infos = env.step(
            {"player_0": Action.LOAD.value, "player_1": Action.NONE.value}
        )
        raw_r0 = 10.0 * (math.log(50.0) - math.log(49.0))
        expected_shaped = raw_r0 * math.cos(math.radians(45.0))

        # Agents receive prosocial SVO-shaped rewards
        assert rewards["player_0"] == pytest.approx(expected_shaped, rel=1e-5)
        assert rewards["player_1"] == pytest.approx(expected_shaped, rel=1e-5)

        # Metrics wrapper (inside SVO) still logs unshaped ecological rewards
        assert truncs["player_0"] is True
        metrics = infos["player_0"]["episode_metrics"]
        assert metrics["reward_total"] == pytest.approx(raw_r0, rel=1e-5)
        assert metrics["agent_rewards"]["agent_0"] == pytest.approx(raw_r0, rel=1e-5)
        assert metrics["agent_rewards"]["agent_1"] == pytest.approx(0.0)
    finally:
        env.close()


def test_recurrent_mappo_agent_hidden_reset_and_ctde_isolation():
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    run_cleanrl = pytest.importorskip("scripts.core.runners.run_cleanrl")

    torch.manual_seed(0)
    T, num_envs, n_agents, obs_dim, act_dim = 4, 2, 2, 10, 6
    batch = num_envs * n_agents
    state_dim = n_agents * obs_dim

    agent = run_cleanrl.MAPPOAgent(obs_dim, state_dim, n_agents, act_dim, recurrent=True)
    h0 = agent.init_hidden(batch, torch.device("cpu"))

    obs_seq = torch.randn(T, batch, obs_dim)
    critic_seq = torch.stack(
        [run_cleanrl.build_critic_input(obs_seq[t], num_envs, n_agents, obs_dim) for t in range(T)]
    )
    dones = torch.zeros(T, batch)
    dones[2, 0] = 1.0  # episode boundary for slot 0 at t=2

    # Verify sequence unroll matches step-by-step unroll (including done reset)
    actions_seq, logp_seq, ent_seq, val_seq, final_h_seq = agent.get_action_and_value_recurrent(
        obs_seq, critic_seq, h0, dones
    )
    assert actions_seq.shape == (T, batch)
    assert logp_seq.shape == (T, batch)
    assert ent_seq.shape == (T, batch)
    assert val_seq.shape == (T, batch, 1)

    h_step = (h0[0].clone(), h0[1].clone())
    step_vals = []
    step_logps = []
    for t in range(T):
        _, lp_t, _, v_t, h_step = agent.get_action_and_value_recurrent(
            obs_seq[t], critic_seq[t], h_step, dones[t], action=actions_seq[t]
        )
        step_logps.append(lp_t)
        step_vals.append(v_t)

    assert torch.allclose(logp_seq, torch.stack(step_logps), atol=1e-5)
    assert torch.allclose(val_seq, torch.stack(step_vals), atol=1e-5)
    assert torch.allclose(final_h_seq[0], h_step[0], atol=1e-5)
    assert torch.allclose(final_h_seq[1], h_step[1], atol=1e-5)

    # Verify CTDE isolation: changing global critic_in does NOT affect actor logprobs
    critic_perturbed = critic_seq + 10.0
    _, logp_perturbed, _, val_perturbed, _ = agent.get_action_and_value_recurrent(
        obs_seq, critic_perturbed, h0, dones, action=actions_seq
    )
    assert torch.allclose(logp_seq, logp_perturbed, atol=1e-6)
    assert not torch.allclose(val_seq, val_perturbed)


def test_adalign_paa_scale_invariant_episode_reset_and_rollout_carry():
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    run_cleanrl = pytest.importorskip("scripts.core.runners.run_cleanrl")

    gamma = 0.5
    beta = 2.0
    # 1 env, 2 agents, 4 timesteps; new episode starts at t=3 (dones[3] = 1)
    adv = torch.tensor(
        [
            [1.0, 2.0],
            [3.0, -1.0],
            [0.5, 4.0],
            [2.0, -3.0],
        ],
        dtype=torch.float32,
    )
    dones = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=torch.float32,
    )

    # beta=0 leaves advantages unchanged
    noop, _ = run_cleanrl.compute_aligned_advantages(adv, dones, gamma, 0.0, num_envs=1, n_agents=2)
    assert torch.allclose(noop, adv)

    aligned, past_end = run_cleanrl.compute_aligned_advantages(
        adv, dones, gamma, beta, num_envs=1, n_agents=2
    )

    # 1. Scale invariance: multiplying advantages by 100x must produce identical aligned advantages
    aligned_100x, past_end_100x = run_cleanrl.compute_aligned_advantages(
        adv * 100.0, dones, gamma, beta, num_envs=1, n_agents=2
    )
    assert torch.allclose(aligned_100x, aligned, atol=1e-5)
    assert torch.allclose(past_end_100x, past_end, atol=1e-5)

    # 2. At t=0 and t=3 (episode start, dones=1), past advantage is 0 so aligned == norm_adv
    norm_adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    assert torch.allclose(aligned[0], norm_adv[0], atol=1e-6)
    assert torch.allclose(aligned[3], norm_adv[3], atol=1e-6)
    # Carried state after t=3 is gamma * norm_adv[3]
    assert torch.allclose(past_end, gamma * norm_adv[3:4], atol=1e-6)

    # 3. Shaping term has unit std before beta*gamma scaling (bounded, no explosion)
    shaping_diff = aligned - norm_adv
    assert float(shaping_diff.std(unbiased=False)) == pytest.approx(beta * gamma, rel=1e-3)

    # 4. Rollout carry is applied at t=0 when dones[0]=0 and cleared when dones[0]=1
    carry = torch.tensor([[1.5, -0.5]], dtype=torch.float32)
    aligned_carried, _ = run_cleanrl.compute_aligned_advantages(
        adv[:2],
        torch.zeros_like(dones[:2]),
        gamma,
        beta,
        num_envs=1,
        n_agents=2,
        initial_past_adv=carry,
    )
    norm_part = (adv[:2] - adv[:2].mean()) / (adv[:2].std(unbiased=False) + 1e-8)
    assert not torch.allclose(aligned_carried[0], norm_part[0])

    dones_reset0 = torch.tensor([[1.0, 1.0], [0.0, 0.0]], dtype=torch.float32)
    aligned_reset, _ = run_cleanrl.compute_aligned_advantages(
        adv[:2], dones_reset0, gamma, beta, num_envs=1, n_agents=2, initial_past_adv=carry
    )
    assert torch.allclose(aligned_reset[0], norm_part[0], atol=1e-6)


def test_run_benchmark_sweep_and_core_plans():
    run_benchmark = pytest.importorskip("scripts.run_benchmark")
    parser = run_benchmark.build_parser()

    sweep_plan = run_benchmark.build_benchmark_plan(parser.parse_args(["--mode", "sweep"]))
    assert len(sweep_plan) == 4
    assert [s.seed for s in sweep_plan] == [99, 99, 99, 99]
    assert [s.preset for s in sweep_plan] == ["fair", "fair", "fair", "fair"]
    for spec, expected_beta in zip(sweep_plan, ("0.0", "0.1", "0.5", "1.0")):
        assert "--recurrent" in spec.train_args
        assert "--num-steps" in spec.train_args
        assert "512" in spec.train_args
        assert "--lr" in spec.train_args and "0.0003" in spec.train_args
        assert "--ent-coef" in spec.train_args and "0.001" in spec.train_args
        assert "--adalign-beta" in spec.train_args
        assert expected_beta in spec.train_args

    core_plan = run_benchmark.build_benchmark_plan(parser.parse_args(["--mode", "core"]))
    # 2 presets (fair, fair_4p) * 7 variants * 5 seeds = 70 runs
    assert len(core_plan) == 70
    assert {s.seed for s in core_plan} == {11, 22, 33, 44, 55}
    assert {s.preset for s in core_plan} == {"fair", "fair_4p"}
    qmix_spec = next(s for s in core_plan if "qmix" in s.name)
    assert "--tau" in qmix_spec.train_args and "0.01" in qmix_spec.train_args
    assert "--target-network-frequency" in qmix_spec.train_args and "1" in qmix_spec.train_args
    dqn_spec = next(s for s in core_plan if "dqn" in s.name)
    assert "--tau" in dqn_spec.train_args and "1.0" in dqn_spec.train_args
    assert "--target-network-frequency" in dqn_spec.train_args and "200" in dqn_spec.train_args
    svo_specs = [s for s in core_plan if "--svo-angle" in s.train_args]
    assert len(svo_specs) == 10
    paa_specs = [s for s in core_plan if "--adalign-beta" in s.train_args]
    assert len(paa_specs) == 10


def test_compare_algorithms_iqm_summary_and_figures(tmp_path):
    import json

    import numpy as np

    compare = pytest.importorskip("scripts.compare_algorithms")

    # 1. Exact continuous IQM check on 5 values: [1, 2, 10, 20, 100]
    #    weights = [0, 0.75, 1.0, 0.75, 0] / 2.5 -> (0.75*2 + 10 + 0.75*20) / 2.5 = 26.5 / 2.5 = 10.6
    vals = np.array([100.0, 1.0, 10.0, 2.0, 20.0])
    assert float(compare.interquartile_mean(vals)) == pytest.approx(10.6)
    pt, lo, hi = compare.bootstrap_iqm_ci(vals, n_bootstrap=200, seed=0)
    assert float(lo) <= float(pt) <= float(hi)

    # 2. Variant-aware label formatting
    assert (
        compare.format_run_label(
            {"library": "CleanRL", "algorithm": "MAPPO", "recurrent": True, "adalign_beta": 1.0},
            "x",
        )
        == "CLEANRL/MAPPO+PAA(1)+GRU"
    )
    assert (
        compare.format_run_label(
            {"library": "CleanRL", "algorithm": "MAPPO", "svo_angle": 45.0},
            "x",
        )
        == "CLEANRL/MAPPO+SVO(45deg)"
    )

    # 3. Synthetic 5-seed runs for both fair (N=2) and fair_4p (N=4) -> plain-text table + curves
    run_dirs = []
    for preset, players, max_food in (("fair", 2, 2), ("fair_4p", 4, 4)):
        for algo, extra_cfg, base_len in (
            ("QMIX", {}, 220.0),
            ("MAPPO", {"svo_angle": 45.0}, 180.0),
        ):
            for seed in (11, 22, 33, 44, 55):
                rdir = tmp_path / f"{algo}_{preset}_s{seed}"
                rdir.mkdir()
                cfg = {
                    "library": "CleanRL",
                    "algorithm": algo,
                    "preset": preset,
                    "environment": {"players": players, "max_num_food": max_food},
                    **extra_cfg,
                }
                (rdir / "config.json").write_text(json.dumps(cfg))
                rows = ["episode,timestep,reward_total,length,foods_collected,food_remaining_end"]
                for ep in range(1, 6):
                    rows.append(
                        f"{ep},{ep * 1000},{10.0 + seed * 0.1},{base_len + seed},{ep},{max_food / 2}"
                    )
                (rdir / "metrics.csv").write_text("\n".join(rows) + "\n")
                run_dirs.append(rdir)

    runs = [compare.load_run(d) for d in run_dirs]
    runs = [r for r in runs if r is not None]
    assert len(runs) == 20

    summary = compare.build_summary_table(runs, n_bootstrap=200)
    assert "## Preset: fair (N=2)" in summary
    assert "## Preset: fair_4p (N=4)" in summary
    assert "CLEANRL/QMIX" in summary
    assert "CLEANRL/MAPPO+SVO(45deg)" in summary

    curves_out = compare.plot_training_curves(
        runs, tmp_path / "training_curves.png", n_bins=10, n_bootstrap=200
    )
    assert curves_out.exists() and curves_out.stat().st_size > 0

    # 4. In-episode r_t food stock trajectory figure (greedy baseline on short horizon)
    traj_out = compare.plot_food_trajectories(
        "fair",
        tmp_path / "food_trajectory_fair.png",
        eval_seeds=(101, 202),
        n_bootstrap=200,
    )
    assert traj_out.exists() and traj_out.stat().st_size > 0


def test_plot_food_trajectories_pools_all_checkpoints_per_label(tmp_path, monkeypatch):
    import numpy as np

    compare = pytest.importorskip("scripts.compare_algorithms")

    seen_calls = []

    def fake_loader(run_dir, _config):
        seen_calls.append(run_dir.name)
        return lambda env, _obs: [0] * len(env.players)

    monkeypatch.setattr(compare, "_load_checkpoint_policy", fake_loader)

    pooled_shapes = {}
    orig_bootstrap = compare.bootstrap_iqm_ci

    def spy_bootstrap(values, **kwargs):
        pooled_shapes[values.shape[0]] = values.shape
        return orig_bootstrap(values, **kwargs)

    monkeypatch.setattr(compare, "bootstrap_iqm_ci", spy_bootstrap)

    fake_runs = [
        {
            "preset": "fair",
            "label": "CLEANRL/QMIX",
            "run_dir": tmp_path / f"qmix_s{s}",
            "config": {},
        }
        for s in (11, 22, 33)
    ]
    out = compare.plot_food_trajectories(
        "fair",
        tmp_path / "pooled.png",
        checkpoint_runs=fake_runs,
        eval_seeds=(101, 202),
        n_bootstrap=100,
    )
    assert out.exists()
    # All 3 checkpoints for the same label must be rolled out (not just the first)
    assert seen_calls == ["qmix_s11", "qmix_s22", "qmix_s33"]
    # 3 trained checkpoints * 2 eval seeds = 6 pooled trajectories passed to bootstrap_iqm_ci
    assert 6 in pooled_shapes
    assert isinstance(pooled_shapes[6], tuple) and pooled_shapes[6][0] == 6
    assert np.allclose(pooled_shapes[6][1], 501)


def test_schelling_diagram_computation_and_plot(tmp_path):
    compare = pytest.importorskip("scripts.compare_algorithms")

    env_cfg = get_preset("fair_4p")
    env_cfg["max_episode_steps"] = 25

    noop = lambda env, _obs: [0] * len(env.players)  # noqa: E731
    greedy = lambda env, _obs: [compare._greedy_action(env, i) for i in range(len(env.players))]  # noqa: E731

    data = compare.compute_schelling_data(env_cfg, noop, greedy, seeds=[101, 202])
    assert data["coop_payoffs"].shape == (2, 4)
    assert data["defect_payoffs"].shape == (2, 4)
    assert data["mean_welfare"].shape == (2, 5)

    out_path, summary = compare.plot_schelling_diagram(
        "fair_4p",
        tmp_path / "schelling_fair_4p.png",
        checkpoint_runs=[],
        coop_label="BASELINE/SUSTAINABLE",
        defect_label="BASELINE/GREEDY",
        n_episodes=2,
        n_bootstrap=50,
    )
    assert out_path.exists() and out_path.stat().st_size > 0
    assert summary["coop_label"] == "BASELINE/SUSTAINABLE"
    assert summary["defect_label"] == "BASELINE/GREEDY"
    assert len(summary["R_c"]) == 4
    assert len(summary["R_d"]) == 4
    assert isinstance(summary["fear"], bool)
    assert isinstance(summary["greed"], bool)


def test_evaluate_baselines_policies():
    baselines = pytest.importorskip("scripts.evaluate_baselines")
    assert set(baselines.BASELINE_REGISTRY.keys()) == {
        "random",
        "stationary",
        "greedy",
        "sustainable",
    }

    env = ForagingEnv(**get_preset("fair"))
    env.reset(seed=0)
    obs = env.observe("player_0")
    assert baselines.stationary_policy(obs, env, "player_0") == 0
    # At full energy (50), sustainable_policy should wait (NONE) rather than waste food
    assert baselines.sustainable_policy(obs, env, "player_0") == 0
    env.close()
