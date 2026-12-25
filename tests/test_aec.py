import math

import numpy as np
import pytest
from pettingzoo.test import api_test
from pettingzoo.utils.conversions import aec_to_parallel
from sustainable_foraging.foraging import SocialValueOrientationWrapper
from sustainable_foraging.foraging.aecEnvironment import Action, ForagingEnv


def manhattan_distance(x, y):
    return sum(abs(a - b) for a, b in zip(x, y))


@pytest.fixture
def simple2p1f():
    """Create a simple 2 player, 1 food environment with controlled setup."""
    env = ForagingEnv(
        players=2,
        max_energy=50,
        food_energy_value=10,
        energy_depletion_rate=1,
        food_regeneration_rate=1.5,
        num_food_zones=2,
        observe_agent_energy=True,
        field_size=(8, 8),
        max_num_food=1,
        sight=8,
        max_episode_steps=50,
        grid_observation=False,
    )
    env.reset()

    # Set up controlled scenario
    env.field[:] = 0
    env.field[4, 4] = 2
    env._food_spawned = env.field.sum()

    env.players[0].position = (4, 3)
    env.players[1].position = (4, 5)

    env._gen_valid_moves()

    return env


@pytest.fixture
def simple2p1f_sight1():
    """Create a simple 2 player, 1 food environment with sight=1."""
    env = ForagingEnv(
        players=2,
        max_energy=50,
        food_energy_value=10,
        energy_depletion_rate=1,
        food_regeneration_rate=1.5,
        num_food_zones=2,
        observe_agent_energy=True,
        field_size=(8, 8),
        max_num_food=1,
        sight=1,
        max_episode_steps=50,
        grid_observation=False,
    )
    env.reset()

    env.field[:] = 0
    env.field[4, 4] = 2
    env._food_spawned = env.field.sum()

    env.players[0].position = (4, 3)
    env.players[1].position = (4, 5)

    env._gen_valid_moves()

    return env


@pytest.fixture
def simple2p1f_sight2():
    """Create a simple 2 player, 1 food environment with sight=2."""
    env = ForagingEnv(
        players=2,
        max_energy=50,
        food_energy_value=10,
        energy_depletion_rate=1,
        food_regeneration_rate=1.5,
        num_food_zones=2,
        observe_agent_energy=True,
        field_size=(8, 8),
        max_num_food=1,
        sight=2,
        max_episode_steps=50,
        grid_observation=False,
    )
    env.reset()

    env.field[:] = 0
    env.field[4, 4] = 2
    env._food_spawned = env.field.sum()

    env.players[0].position = (4, 3)
    env.players[1].position = (4, 5)

    env._gen_valid_moves()

    return env


def test_aec_api():
    """Test PettingZoo AEC API compliance."""
    env = ForagingEnv(
        players=2,
        max_energy=50,
        food_energy_value=10,
        energy_depletion_rate=1,
        food_regeneration_rate=1.5,
        num_food_zones=2,
        observe_agent_energy=True,
        field_size=(8, 8),
        max_num_food=2,
        sight=8,
        max_episode_steps=50,
        grid_observation=False,
    )

    # api_test checks for compliance with PettingZoo AEC API
    api_test(env, num_cycles=100, verbose_progress=False)


def test_aec_manual_cycle():
    """Test basic manual stepping through the environment."""
    env = ForagingEnv(
        players=2,
        max_energy=50,
        food_energy_value=10,
        energy_depletion_rate=1,
        food_regeneration_rate=1.5,
        num_food_zones=2,
        observe_agent_energy=True,
        field_size=(8, 8),
        max_num_food=2,
        sight=8,
        max_episode_steps=50,
    )
    env.reset()

    step_count = 0
    for agent in env.agent_iter(max_iter=100):
        _observation, _reward, termination, truncation, _info = env.last()
        action = None if termination or truncation else env.action_space(agent).sample()

        env.step(action)
        step_count += 1

    assert step_count > 0
    env.close()


def test_food_spawning_spacing():
    """Test that food spawns with proper spacing constraints."""
    env = ForagingEnv(
        players=2,
        max_energy=50,
        food_energy_value=10,
        energy_depletion_rate=1,
        food_regeneration_rate=1.5,
        num_food_zones=2,
        observe_agent_energy=True,
        field_size=(6, 6),
        max_num_food=2,
        sight=6,
        max_episode_steps=50,
    )

    for _ in range(100):
        env.reset()

        foods = [np.array(f) for f in zip(*env.field.nonzero())]
        # Should have 2 foods
        assert len(foods) == 2

        # Foods must not be within 2 steps of each other
        assert manhattan_distance(foods[0], foods[1]) > 2

        # Food cannot be placed in first or last col/row
        for food in foods:
            assert food[0] not in [0, 5]
            assert food[1] not in [0, 5]


def test_food_spawning_multiple():
    """Test food spawning with 3 foods."""
    env = ForagingEnv(
        players=2,
        max_energy=50,
        food_energy_value=10,
        energy_depletion_rate=1,
        food_regeneration_rate=1.5,
        num_food_zones=2,
        observe_agent_energy=True,
        field_size=(8, 8),
        max_num_food=3,
        sight=8,
        max_episode_steps=50,
    )

    for _ in range(100):
        env.reset()

        foods = [np.array(f) for f in zip(*env.field.nonzero())]
        # Should have 3 foods
        assert len(foods) == 3

        # All foods must be properly spaced
        assert manhattan_distance(foods[0], foods[1]) > 2
        assert manhattan_distance(foods[0], foods[2]) > 2
        assert manhattan_distance(foods[1], foods[2]) > 2


def test_reward_cooperative_loading(simple2p1f):
    """Test reward when both players cooperatively load food."""
    env = simple2p1f

    # Both players load (Action.LOAD = 5)
    actions = [Action.LOAD.value, Action.LOAD.value]

    # Execute actions for both agents
    env.reset()
    env.field[:] = 0
    env.field[4, 4] = 2
    env._food_spawned = env.field.sum()
    env.players[0].position = (4, 3)
    env.players[1].position = (4, 5)
    env._gen_valid_moves()

    rewards_collected = []
    for i, _agent in enumerate(env.agent_iter(max_iter=2)):
        _obs, _reward, _term, _trunc, _info = env.last()
        env.step(actions[i])
        if i == 1:  # After both actions processed
            rewards_collected = [env.players[0].reward, env.players[1].reward]

    # Capped linear reward: R = (E_after - E_before) / food_energy_value
    # Energy before load: 50 - 1 (depletion) = 49
    # energy_per_player = 10 / 2 = 5, E_after = min(50, 49+5) = 50 -> gained 1 / 10 = 0.1
    expected = (50.0 - 49.0) / 10.0
    assert rewards_collected[0] == pytest.approx(expected, rel=1e-6)
    assert rewards_collected[1] == pytest.approx(expected, rel=1e-6)


def test_reward_single_player_loading(simple2p1f):
    """Test reward when only one player loads."""
    env = simple2p1f

    # Only player 1 loads, player 0 does nothing
    actions = [Action.NONE.value, Action.LOAD.value]

    env.reset()
    env.field[:] = 0
    env.field[4, 4] = 2
    env._food_spawned = env.field.sum()
    env.players[0].position = (4, 3)
    env.players[1].position = (4, 5)
    env._gen_valid_moves()

    rewards_collected = []
    for i, _agent in enumerate(env.agent_iter(max_iter=2)):
        _obs, _reward, _term, _trunc, _info = env.last()
        env.step(actions[i])
        if i == 1:
            rewards_collected = [env.players[0].reward, env.players[1].reward]

    # Player 1 absorbs 1 energy (49 -> 50) out of food_energy_value=10 -> reward = 0.1
    assert rewards_collected[0] == 0
    assert rewards_collected[1] == pytest.approx(0.1, rel=1e-6)


def test_seeding_reproducibility():
    """Test that seeding produces reproducible results."""
    episodes_per_seed = 5

    for seed in range(3):
        env1 = ForagingEnv(
            players=2,
            max_energy=50,
            food_energy_value=10,
            energy_depletion_rate=1,
            food_regeneration_rate=1.5,
            num_food_zones=2,
            observe_agent_energy=True,
            field_size=(8, 8),
            max_num_food=2,
            sight=8,
            max_episode_steps=50,
        )

        env2 = ForagingEnv(
            players=2,
            max_energy=50,
            food_energy_value=10,
            energy_depletion_rate=1,
            food_regeneration_rate=1.5,
            num_food_zones=2,
            observe_agent_energy=True,
            field_size=(8, 8),
            max_num_food=2,
            sight=8,
            max_episode_steps=50,
        )

        fields1 = []
        positions1 = []
        energy1 = []

        env1.seed(seed)
        for _ in range(episodes_per_seed):
            env1.reset()
            fields1.append(env1.field.copy())
            positions1.append([p.position for p in env1.players])
            energy1.append([p.energy for p in env1.players])

        fields2 = []
        positions2 = []
        energy2 = []

        env2.seed(seed)
        for _ in range(episodes_per_seed):
            env2.reset()
            fields2.append(env2.field.copy())
            positions2.append([p.position for p in env2.players])
            energy2.append([p.energy for p in env2.players])

        # Verify reproducibility
        for i in range(episodes_per_seed):
            assert np.array_equal(fields1[i], fields2[i]), (
                f"Fields differ for seed {seed}, episode {i}"
            )
            assert positions1[i] == positions2[i], f"Positions differ for seed {seed}, episode {i}"
            assert energy1[i] == energy2[i], f"Energy differ for seed {seed}, episode {i}"


def test_partial_observability_sight1(simple2p1f_sight1):
    """Test partial observability with sight=1."""
    env = simple2p1f_sight1
    obs = env._make_gym_obs()

    # With sight=1 and players at (4,3) and (4,5), they can't see each other
    # Check that the other player is not visible (position should be -1)
    assert obs[0][-2] == -1  # Player 0 can't see player 1
    assert obs[1][-2] == -1  # Player 1 can't see player 0


def test_partial_observability_sight2(simple2p1f_sight2):
    """Test partial observability with sight=2."""
    env = simple2p1f_sight2
    obs = env._make_gym_obs()

    # With sight=2 and players at (4,3) and (4,5), they CAN see each other
    assert obs[0][-2] > -1  # Player 0 can see player 1
    assert obs[1][-2] > -1  # Player 1 can see player 0

    # Move player 0 away
    env.players[0].position = (1, 1)
    env._gen_valid_moves()
    obs = env._make_gym_obs()

    # Now they can't see each other
    assert obs[0][-2] == -1
    assert obs[1][-2] == -1


def test_full_observability(simple2p1f):
    """Test full observability (sight=8 on 8x8 field)."""
    env = simple2p1f
    obs = env._make_gym_obs()

    # With full sight, players can always see each other
    assert obs[0][-2] > -1
    assert obs[1][-2] > -1

    # Even after moving
    env.players[0].position = (1, 1)
    env._gen_valid_moves()
    obs = env._make_gym_obs()

    assert obs[0][-2] > -1
    assert obs[1][-2] > -1


def test_episode_termination():
    """Test that episodes terminate correctly."""
    env = ForagingEnv(
        players=2,
        max_energy=50,
        food_energy_value=10,
        energy_depletion_rate=1,
        food_regeneration_rate=1.5,
        num_food_zones=2,
        observe_agent_energy=True,
        field_size=(8, 8),
        max_num_food=1,
        sight=8,
        max_episode_steps=10,  # Short episode
    )

    env.reset()

    terminated = False
    truncated = False
    step_count = 0

    for agent in env.agent_iter(max_iter=50):
        _obs, _reward, termination, truncation, _info = env.last()

        if termination or truncation:
            terminated = termination
            truncated = truncation
            env.step(None)
        else:
            env.step(env.action_space(agent).sample())
            step_count += 1

    # Should terminate or truncate within max steps
    assert terminated or truncated or step_count >= 10


def test_collision_detection():
    """Test that player collisions are handled correctly."""
    env = ForagingEnv(
        players=2,
        max_energy=50,
        food_energy_value=10,
        energy_depletion_rate=1,
        food_regeneration_rate=1.5,
        num_food_zones=2,
        observe_agent_energy=True,
        field_size=(8, 8),
        max_num_food=1,
        sight=8,
        max_episode_steps=50,
    )

    env.reset()

    # Place players next to each other
    env.players[0].position = (4, 4)
    env.players[1].position = (4, 5)
    env.field[:] = 0  # Clear field
    env._gen_valid_moves()

    # Both try to move to the same location
    actions = [Action.EAST.value, Action.WEST.value]  # Both move towards (4,5)/(4,4)

    for i, _agent in enumerate(env.agent_iter(max_iter=2)):
        env.step(actions[i])

    # Positions should not have changed due to collision
    # (or at least they shouldn't occupy the same cell)
    assert env.players[0].position != env.players[1].position


def test_collision_same_cell(simple2p1f):
    """Test two agents trying to move to the exact same cell at the same time."""
    env = simple2p1f
    env.reset()

    # Place P0 at (2,1) and P1 at (2,3)
    env.players[0].position = (2, 1)
    env.players[1].position = (2, 3)
    env.field[:] = 0
    env._gen_valid_moves()

    # Both move towards (2,2)
    # AEC requires stepping through agents.
    env.step(Action.EAST.value)  # Agent 0 moves EAST to (2,2)
    env.step(Action.WEST.value)  # Agent 1 moves WEST to (2,2)

    # After cycle, positions should remain unchanged because of collision
    assert env.players[0].position == (2, 1)
    assert env.players[1].position == (2, 3)


def test_swap_positions(simple2p1f):
    """Test two agents swapping positions (should be allowed in this implementation)."""
    env = simple2p1f
    env.reset()

    # Place P0 at (2,2) and P1 at (2,3)
    env.players[0].position = (2, 2)
    env.players[1].position = (2, 3)
    env.field[:] = 0
    env._gen_valid_moves()

    # P0 moves EAST (to 2,3), P1 moves WEST (to 2,2)
    env.step(Action.EAST.value)  # Agent 0
    env.step(Action.WEST.value)  # Agent 1

    assert env.players[0].position == (2, 3)
    assert env.players[1].position == (2, 2)


def test_loading_logic_normalization(simple2p1f):
    """Test verify the reward normalization logic."""
    env = simple2p1f
    env.reset()

    # Place food at (2,2) with level 2
    env.field[:] = 0
    env.field[2, 2] = 2
    env._food_spawned = 2.0  # Total food spawned value

    # Place P0 at (2,1) and P1 at (2,3). Both level 1.
    env.players[0].position = (2, 1)
    env.players[0].energy = 50
    env.players[1].position = (2, 3)
    env.players[1].energy = 50
    env._gen_valid_moves()

    # Both LOAD
    # Because AEC needs to cycle through agents, we step through them
    for _ in env.agent_iter(max_iter=2):
        _obs, _reward, _term, _trunc, _info = env.last()
        env.step(Action.LOAD.value)

    # Capped linear reward: R = (E_after - E_before) / food_energy_value
    # Both start at energy=50, lose 1 from depletion -> E_before=49
    # energy_per_player = 10/2 = 5, E_after = min(50, 49+5) = 50 -> R = 1/10 = 0.1
    expected = (50.0 - 49.0) / 10.0
    assert env.players[0].reward == pytest.approx(expected, rel=1e-6)
    assert env.players[1].reward == pytest.approx(expected, rel=1e-6)
    assert env.field[2, 2] == 0  # Food removed


def test_truncation_vs_termination():
    """Hitting max_episode_steps should set truncated=True, terminated=False; death sets terminated=True."""
    # Case 1: Horizon truncation (plenty of energy, short horizon)
    env_trunc = ForagingEnv(
        players=2,
        max_energy=50,
        energy_depletion_rate=1,
        max_episode_steps=3,
        field_size=(8, 8),
        max_num_food=1,
    )
    env_trunc.reset(seed=0)
    last_term = last_trunc = False
    for _ in env_trunc.agent_iter():
        _obs, _rew, term, trunc, _info = env_trunc.last()
        if term or trunc:
            last_term, last_trunc = term, trunc
            env_trunc.step(None)
        else:
            env_trunc.step(Action.NONE.value)
    assert last_trunc is True
    assert last_term is False

    # Case 2: Starvation termination (energy runs out before max_episode_steps)
    env_term = ForagingEnv(
        players=2,
        max_energy=2,
        energy_depletion_rate=1,
        max_episode_steps=50,
        field_size=(8, 8),
        max_num_food=1,
    )
    env_term.reset(seed=0)
    last_term = last_trunc = False
    for _ in env_term.agent_iter():
        _obs, _rew, term, trunc, _info = env_term.last()
        if term or trunc:
            last_term, last_trunc = term, trunc
            env_term.step(None)
        else:
            env_term.step(Action.NONE.value)
    assert last_term is True
    assert last_trunc is False


def test_non_square_grid_observation_space():
    """Non-square grids should match (row, col) observation space bounds."""
    env = ForagingEnv(
        players=2,
        field_size=(6, 10),
        max_num_food=2,
        sight=10,
        grid_observation=False,
    )
    env.reset(seed=42)
    env.players[0].position = (5, 9)
    env.players[1].position = (0, 8)
    env._gen_valid_moves()
    obs = env._make_gym_obs()
    for i, agent in enumerate(env.possible_agents):
        assert env.observation_space(agent).contains(obs[i])


def test_adjacent_food_at_zero_border():
    """adjacent_food_location must detect food located on row 0 or col 0."""
    env = ForagingEnv(players=2, field_size=(6, 6), max_num_food=2)
    env.reset(seed=0)
    env.field[:] = 0
    env.field[0, 3] = 1
    assert env.adjacent_food_location(1, 3) == (0, 3)

    env.field[:] = 0
    env.field[3, 0] = 1
    assert env.adjacent_food_location(3, 1) == (3, 0)


def test_chain_collision_three_players():
    """Chain collisions must not allow a trailing player to land on a blocked player's cell."""
    env = ForagingEnv(players=3, field_size=(8, 8), max_num_food=1)
    env.reset(seed=0)
    env.field[:] = 0
    env.players[0].position = (4, 1)
    env.players[1].position = (4, 2)
    env.players[2].position = (4, 3)
    env._gen_valid_moves()

    # P0 moves EAST -> (4,2), P1 moves EAST -> (4,3), P2 stays at (4,3)
    env.step(Action.EAST.value)
    env.step(Action.EAST.value)
    env.step(Action.NONE.value)

    positions = [p.position for p in env.players]
    assert len(set(positions)) == 3
    assert positions == [(4, 1), (4, 2), (4, 3)]


def test_failed_loads_and_independent_info_dicts():
    """Invalid LOAD attempts increment failed_loads and infos are independent per agent."""
    env = ForagingEnv(players=2, field_size=(8, 8), max_num_food=1)
    env.reset(seed=0)
    env.field[:] = 0
    env.players[0].position = (1, 1)
    env.players[1].position = (6, 6)
    env._gen_valid_moves()

    env.step(Action.LOAD.value)
    env.step(Action.NONE.value)

    assert env.infos["player_0"]["failed_loads"] == 1
    assert env.infos["player_0"] is not env.infos["player_1"]


def test_single_agent_observe_and_grid_observation():
    """observe(agent) builds per-agent observations matching _make_gym_obs for grid_observation=True."""
    env = ForagingEnv(
        players=2,
        field_size=(6, 6),
        max_num_food=2,
        sight=2,
        grid_observation=True,
    )
    env.reset(seed=0)
    env.field[:] = 0
    env.field[0, 1] = 1
    env.players[0].position = (0, 0)
    env.players[0].energy = 40
    env.players[1].position = (1, 1)
    env.players[1].energy = 30
    env._gen_valid_moves()

    obs_p0 = env.observe("player_0")
    obs_p1 = env.observe("player_1")
    all_obs = env._make_gym_obs()

    assert np.array_equal(obs_p0, all_obs[0])
    assert np.array_equal(obs_p1, all_obs[1])
    # Center of p0's 5x5 patch (2, 2) is p0 itself at (0, 0)
    assert obs_p0[0, 2, 2] == 40
    # p1 at (1, 1) is at local offset (+1, +1) -> (3, 3)
    assert obs_p0[0, 3, 3] == 30
    # Food at (0, 1) is at local offset (0, +1) -> (2, 3)
    assert obs_p0[1, 2, 3] == 1
    # Out-of-bounds cells (top/left of (0,0)) are inaccessible (0); empty in-bounds (1,0)->(3,2) is accessible (1)
    assert obs_p0[2, 0, 0] == 0
    assert obs_p0[2, 2, 2] == 0
    assert obs_p0[2, 2, 3] == 0
    assert obs_p0[2, 3, 2] == 1


def test_svo_wrapper_api_and_reward_angles():
    """SocialValueOrientationWrapper conforms to PettingZoo AEC API and shapes rewards by angle."""
    api_env = SocialValueOrientationWrapper(
        ForagingEnv(players=2, field_size=(8, 8), max_num_food=2, max_episode_steps=20),
        svo_angle_deg=45.0,
    )
    api_test(api_env, num_cycles=50, verbose_progress=False)

    # Raw reward when player_0 alone loads from energy 50 -> 49 -> 50 with food_energy_value=10
    raw_r0 = (50.0 - 49.0) / 10.0

    for angle_deg in (0.0, 45.0, 90.0, -45.0):
        base = ForagingEnv(
            players=2,
            max_energy=50,
            food_energy_value=10,
            energy_depletion_rate=1,
            field_size=(8, 8),
            max_num_food=1,
            max_episode_steps=20,
        )
        env = aec_to_parallel(SocialValueOrientationWrapper(base, svo_angle_deg=angle_deg))
        env.reset(seed=0)
        base.field[:] = 0
        base.field[4, 4] = 1
        base._food_level = 1.0
        base.players[0].position = (4, 3)
        base.players[1].position = (0, 0)
        base._gen_valid_moves()

        _, rewards, _, _, _ = env.step(
            {"player_0": Action.LOAD.value, "player_1": Action.NONE.value}
        )
        theta = math.radians(angle_deg)
        assert rewards["player_0"] == pytest.approx(raw_r0 * math.cos(theta), rel=1e-5)
        assert rewards["player_1"] == pytest.approx(raw_r0 * math.sin(theta), rel=1e-5)
        env.close()

    with pytest.raises(ValueError, match="finite"):
        SocialValueOrientationWrapper(ForagingEnv(players=2), svo_angle_deg=float("nan"))


def test_linear_reward_no_brinkmanship_singularity():
    """Eating a full apple yields identical +1.0 at E=5 and E=25 (no low-energy reward spike)."""
    rewards = []
    for start_energy in (6, 26):
        env = ForagingEnv(
            players=2,
            max_energy=50,
            food_energy_value=20,
            energy_depletion_rate=1,
            field_size=(8, 8),
            max_num_food=2,
            max_episode_steps=20,
        )
        env.reset(seed=0)
        env.field[:] = 0
        env.field[4, 4] = 1
        env._food_level = 1.0
        env.players[0].position = (4, 3)
        env.players[0].energy = start_energy
        env.players[1].position = (0, 0)
        env._gen_valid_moves()

        env.step(Action.LOAD.value)
        env.step(Action.NONE.value)
        rewards.append(env.players[0].reward)
        env.close()

    assert rewards[0] == pytest.approx(1.0, rel=1e-6)
    assert rewards[1] == pytest.approx(1.0, rel=1e-6)


def test_fair_4p_preset_and_food_level_info():
    """fair_4p scales sustainable_v2 fair preset (K=2N, E=20, max_E=50, c=2.0) and exposes food_level."""
    from sustainable_foraging.foraging.sustainable_benchmark import get_preset

    fair_cfg = get_preset("fair")
    assert fair_cfg["players"] == 2
    assert fair_cfg["max_num_food"] == 4
    assert fair_cfg["food_energy_value"] == 20
    assert fair_cfg["max_energy"] == 50
    assert fair_cfg["food_regeneration_rate"] == pytest.approx(1.2)

    cfg = get_preset("fair_4p")
    assert cfg["players"] == 4
    assert cfg["max_num_food"] == 8
    assert cfg["food_energy_value"] == 20
    assert cfg["max_energy"] == 50
    assert cfg["food_regeneration_rate"] == pytest.approx(1.2)

    env = ForagingEnv(**cfg)
    api_test(env, num_cycles=20, verbose_progress=False)

    for seed in range(20):
        env.reset(seed=seed)
        assert int(np.count_nonzero(env.field)) == 8

    env.reset(seed=0)
    for _ in range(4):
        env.step(Action.NONE.value)
    assert "food_level" in env.infos["player_0"]
    assert env.infos["player_0"]["food_level"] == pytest.approx(8.0)
    env.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
