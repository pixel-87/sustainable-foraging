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
