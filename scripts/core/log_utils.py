"""Metrics accumulation wrapper and info extraction helpers for PettingZoo AEC."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from pettingzoo.utils.wrappers import BaseWrapper


def extract_episode_metrics(infos: Any) -> list[dict[str, Any]]:
    """Extract all ``episode_metrics`` dicts from Gymnasium/SuperSuit/SB3 step ``infos``.

    Handles:
      - list/tuple of per-env info dicts (SB3 / older SuperSuit)
      - single info dict (Gymnasium VectorEnv dict-of-arrays or single env)
    """
    metrics_list: list[dict[str, Any]] = []
    if isinstance(infos, (list, tuple)):
        for info in infos:
            if isinstance(info, dict) and "episode_metrics" in info:
                metrics_list.append(info["episode_metrics"])
    elif isinstance(infos, dict):
        if "episode_metrics" in infos:
            val = infos["episode_metrics"]
            if isinstance(val, dict):
                metrics_list.append(val)
            else:
                mask = infos.get("_episode_metrics")
                for i, item in enumerate(val):
                    if (mask is None or mask[i]) and isinstance(item, dict):
                        metrics_list.append(item)
        if "final_info" in infos:
            final_infos = infos["final_info"]
            mask = infos.get("_final_info")
            for i, item in enumerate(final_infos):
                if (
                    (mask is None or mask[i])
                    and isinstance(item, dict)
                    and "episode_metrics" in item
                ):
                    metrics_list.append(item["episode_metrics"])
    return metrics_list


class ForagingMetricsWrapper(BaseWrapper):
    """AEC wrapper that accumulates step-level metrics into episode-level metrics."""

    def __init__(self, env: Any) -> None:
        super().__init__(env)
        self._reset_metrics()

    def _reset_metrics(self) -> None:
        self._ep_reward = 0.0
        self._ep_length = 0
        self._foods = 0
        self._coop = 0
        self._solo = 0
        self._failed = 0
        self._collisions = 0
        self._action_counts: dict[str, int] = defaultdict(int)
        self._agent_rewards: dict[str, float] = defaultdict(float)
        self._food_remaining = 0

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        super().reset(seed=seed, options=options)
        self._reset_metrics()

    def step(self, action: Any) -> None:
        agent = self.agent_selection
        was_done = self.terminations[agent] or self.truncations[agent]

        # Must check is_last() BEFORE super().step(), because step() advances _agent_selector.
        agent_selector = getattr(self.unwrapped, "_agent_selector", None)
        is_last_agent = bool(agent_selector and agent_selector.is_last())

        super().step(action)

        if was_done or not is_last_agent:
            return

        info = self.infos.get(agent, {})
        self._ep_length += 1
        self._foods += info.get("foods_collected", 0)
        self._coop += info.get("cooperative_collections", 0)
        self._solo += info.get("solo_collections", 0)
        self._failed += info.get("failed_loads", 0)
        self._collisions += info.get("collisions", 0)
        self._food_remaining = info.get("food_remaining", 0)

        for act_name, count in info.get("action_counts", {}).items():
            self._action_counts[act_name] += count

        per_agent_rewards = info.get("per_agent_rewards")
        if per_agent_rewards is not None:
            for j, r in enumerate(per_agent_rewards):
                self._agent_rewards[f"agent_{j}"] += float(r)
            self._ep_reward += float(sum(per_agent_rewards))
        else:
            self._ep_reward += float(sum(self.rewards.values()))

        # Attach metrics once per environment (on the first agent) when the episode ends,
        # preventing n_agents-fold duplicate logging across SB3/CleanRL/RLlib.
        if any(self.terminations.values()) or any(self.truncations.values()):
            # Record TimeLimit.truncated + terminal_observation so SB3 and CleanRL can
            # bootstrap properly across horizon truncation before SuperSuit auto-resets.
            for a in self.agents:
                if self.truncations.get(a, False) and not self.terminations.get(a, False):
                    self.infos[a]["TimeLimit.truncated"] = True
                    self.infos[a]["terminal_observation"] = self.observe(a)

            primary_agent = self.possible_agents[0]
            if primary_agent in self.infos:
                self.infos[primary_agent]["episode_metrics"] = {
                    "reward_total": self._ep_reward,
                    "length": self._ep_length,
                    "foods_collected": self._foods,
                    "cooperative_collections": self._coop,
                    "solo_collections": self._solo,
                    "failed_loads": self._failed,
                    "collisions": self._collisions,
                    "food_remaining_end": self._food_remaining,
                    "action_counts": dict(self._action_counts),
                    "agent_rewards": dict(self._agent_rewards),
                }
