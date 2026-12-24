"""PettingZoo AEC wrappers for the Sustainable Foraging environment."""

from __future__ import annotations

import math
from typing import Any

from pettingzoo.utils.wrappers import BaseWrapper


class SocialValueOrientationWrapper(BaseWrapper):
    """Shapes per-agent rewards according to a Social Value Orientation (SVO) angle.

    For each agent ``i`` with raw reward ``r_i`` and other active agents' mean
    reward ``r_other``:

        r'_i = r_i * cos(theta) + r_other * sin(theta)

    Common angles (in degrees):
      - ``0``   : purely individualistic / selfish
      - ``45``  : prosocial / utilitarian (equal weight on self and others)
      - ``90``  : purely altruistic
      - ``-45`` : competitive
    """

    def __init__(self, env: Any, svo_angle_deg: float = 0.0) -> None:
        super().__init__(env)
        if not math.isfinite(svo_angle_deg):
            raise ValueError(f"svo_angle_deg must be finite, got {svo_angle_deg}")
        self.svo_angle_deg = float(svo_angle_deg)
        theta = math.radians(self.svo_angle_deg)
        self._cos_theta = math.cos(theta)
        self._sin_theta = math.sin(theta)

    def step(self, action: Any) -> None:
        agent = self.agent_selection
        was_done = self.terminations[agent] or self.truncations[agent]

        super().step(action)

        if was_done or self.svo_angle_deg == 0.0 or len(self.rewards) <= 1:
            return

        raw_rewards = dict(self.rewards)
        if not any(raw_rewards.values()):
            return

        n_agents = len(raw_rewards)
        total_raw = sum(raw_rewards.values())
        for a, r_i in raw_rewards.items():
            mean_other = (total_raw - r_i) / (n_agents - 1)
            shaped = float(r_i * self._cos_theta + mean_other * self._sin_theta)
            delta = shaped - r_i
            self.rewards[a] = shaped
            self._cumulative_rewards[a] += delta
