from __future__ import annotations

import numpy as np


class HeuristicAgent:
    """Small baseline policy for smoke tests and the built-in opponent."""

    def __init__(self, launch_cadence: int = 14):
        self.launch_cadence = launch_cadence

    def act(self, env, team: int) -> int:
        if env.defcon > 1:
            return 1

        own_incoming = sum(1 for missile in env.missiles if missile.team != team)
        if own_incoming >= 2 and env.tick % 4 != 0:
            return 1

        if env.tick % self.launch_cadence == 0:
            enemy_cities = [idx for idx, city in enumerate(env.cities) if city.team != team]
            living = [idx for idx in enemy_cities if env.cities[idx].population > 0]
            if living:
                target = max(living, key=lambda idx: env.cities[idx].population)
                return 3 + enemy_cities.index(target)

        return int(np.random.default_rng(env.tick + team).integers(0, 3))
