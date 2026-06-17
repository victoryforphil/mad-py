from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ModuleNotFoundError:
    gym, spaces = None, None

from mad_py.types import City, Missile, Silo


class MADEnv(gym.Env if gym is not None else object):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        *,
        score_mode: str = "default",
        max_ticks: int = 900,
        level_ticks: int = 90,
        missile_speed: float = 0.018,
        render_mode: str | None = None,
    ):
        if score_mode not in {"default", "survivor", "genocide"}:
            raise ValueError("score_mode must be default, survivor, or genocide")

        self.score_mode = score_mode
        self.max_ticks = max_ticks
        self.level_ticks = level_ticks
        self.missile_speed = missile_speed
        self.render_mode = render_mode

        space_module = spaces if spaces is not None else _FallbackSpaces
        self.action_space = space_module.Discrete(7)
        self.observation_space = space_module.Box(low=-1.0, high=1.0, shape=(26,), dtype=np.float32)

        self.rng = np.random.default_rng()
        self.viewer = None
        self.reset()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if gym is not None:
            super().reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.tick = 0
        self.defcon = 5
        self.last_score = 0.0
        self.events: list[str] = []
        self.cities = [replace(city) for city in _DEFAULT_CITIES]
        self.silos = [replace(silo) for silo in _DEFAULT_SILOS]
        self.missiles: list[Missile] = []
        return self._obs(), self._info()

    def step(self, action: int):
        self.events = []
        self.tick += 1
        self.defcon = max(1, 5 - self.tick // self.level_ticks)

        self._apply_action(team=0, action=int(action))
        self._apply_action(team=1, action=self._opponent_action())
        self._move_missiles()
        self._intercept_missiles()
        self._impact_missiles()
        self._cooldown_silos()

        score = self._score(team=0)
        reward = score - self.last_score
        self.last_score = score

        terminated = self._team_population(0) <= 0 or self._team_population(1) <= 0
        truncated = self.tick >= self.max_ticks or self._all_ammo_spent()

        if self.render_mode == "human":
            self.render()

        return self._obs(), float(reward), terminated, truncated, self._info()

    def render(self):
        from mad_py.render import Viewer

        if self.viewer is None:
            self.viewer = Viewer()
        return self.viewer.render(self)

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    def launch(self, team: int, enemy_city_offset: int) -> bool:
        enemy_cities = [idx for idx, city in enumerate(self.cities) if city.team != team]
        if not 0 <= enemy_city_offset < len(enemy_cities):
            return False
        if self.defcon > 1:
            self.events.append("launch denied before DEFCON 1")
            return False

        silo = self._ready_silo(team)
        if silo is None:
            return False

        target_city = enemy_cities[enemy_city_offset]
        silo.ammo -= 1
        silo.reload = 18
        silo.mode = "launch"
        self.missiles.append(
            Missile(
                team=team,
                source_x=silo.x,
                source_y=silo.y,
                target_city=target_city,
                x=silo.x,
                y=silo.y,
            )
        )
        self.events.append(f"team {team} launched at {self.cities[target_city].name}")
        return True

    def _apply_action(self, team: int, action: int) -> None:
        if action == 1:
            for silo in self._team_silos(team):
                silo.mode = "defense"
            return
        if action == 2:
            for silo in self._team_silos(team):
                silo.mode = "launch"
            return
        if action >= 3:
            self.launch(team, action - 3)

    def _opponent_action(self) -> int:
        if self.defcon > 1:
            return 1
        incoming = sum(1 for missile in self.missiles if missile.team == 0)
        if incoming > 1 and self.tick % 3:
            return 1
        if self.tick % 16 == 0:
            enemy_cities = [idx for idx, city in enumerate(self.cities) if city.team == 0]
            target = max(enemy_cities, key=lambda idx: self.cities[idx].population)
            return 3 + enemy_cities.index(target)
        return 0

    def _move_missiles(self) -> None:
        for missile in self.missiles:
            target = self.cities[missile.target_city]
            missile.progress = min(1.0, missile.progress + self.missile_speed)
            missile.x = missile.source_x + (target.x - missile.source_x) * missile.progress
            missile.y = missile.source_y + (target.y - missile.source_y) * missile.progress

    def _intercept_missiles(self) -> None:
        for missile in self.missiles:
            if missile.intercepted:
                continue
            for silo in self._team_silos(1 - missile.team):
                if silo.mode != "defense" or silo.reload > 0:
                    continue
                distance = np.hypot(missile.x - silo.x, missile.y - silo.y)
                if distance < 0.16 and self.rng.random() < 0.45:
                    missile.intercepted = True
                    silo.reload = 4
                    self.events.append("missile intercepted")
                    break

    def _impact_missiles(self) -> None:
        survivors = []
        for missile in self.missiles:
            if missile.intercepted:
                continue
            if missile.progress < 1.0:
                survivors.append(missile)
                continue
            city = self.cities[missile.target_city]
            damage = min(city.population, 6.0 + float(self.rng.uniform(0.0, 4.0)))
            city.population -= damage
            self.events.append(f"{city.name} lost {damage:.1f}M")
        self.missiles = survivors

    def _cooldown_silos(self) -> None:
        for silo in self.silos:
            silo.reload = max(0, silo.reload - 1)

    def _ready_silo(self, team: int) -> Silo | None:
        candidates = [silo for silo in self._team_silos(team) if silo.ammo > 0 and silo.reload == 0]
        if not candidates:
            return None
        return max(candidates, key=lambda silo: silo.ammo)

    def _team_silos(self, team: int) -> list[Silo]:
        return [silo for silo in self.silos if silo.team == team]

    def _team_population(self, team: int) -> float:
        return sum(city.population for city in self.cities if city.team == team)

    def _team_ammo(self, team: int) -> int:
        return sum(silo.ammo for silo in self._team_silos(team))

    def _all_ammo_spent(self) -> bool:
        return self._team_ammo(0) == 0 and self._team_ammo(1) == 0 and not self.missiles

    def _score(self, team: int) -> float:
        own_start = _START_POP[team]
        enemy_start = _START_POP[1 - team]
        own_dead = own_start - self._team_population(team)
        enemy_dead = enemy_start - self._team_population(1 - team)

        if self.score_mode == "survivor":
            return self._team_population(team)
        if self.score_mode == "genocide":
            return enemy_dead
        return 2.0 * enemy_dead - own_dead

    def _obs(self) -> np.ndarray:
        own_cities = [city.population / 30.0 for city in self.cities if city.team == 0]
        enemy_cities = [city.population / 30.0 for city in self.cities if city.team == 1]
        own_silos = self._team_silos(0)
        enemy_silos = self._team_silos(1)
        incoming = [missile for missile in self.missiles if missile.team == 1]
        outgoing = [missile for missile in self.missiles if missile.team == 0]

        values = [
            self.defcon / 5.0,
            self.tick / self.max_ticks,
            self._team_population(0) / _START_POP[0],
            self._team_population(1) / _START_POP[1],
            self._team_ammo(0) / 8.0,
            self._team_ammo(1) / 8.0,
            len(incoming) / 8.0,
            len(outgoing) / 8.0,
            sum(silo.mode == "defense" for silo in own_silos) / len(own_silos),
            sum(silo.mode == "defense" for silo in enemy_silos) / len(enemy_silos),
            *own_cities,
            *enemy_cities,
        ]

        for missile in incoming[:4]:
            values.extend([missile.x * 2.0 - 1.0, missile.y * 2.0 - 1.0])
        while len(values) < 26:
            values.append(0.0)
        return np.asarray(values[:26], dtype=np.float32)

    def _info(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "defcon": self.defcon,
            "score": self.last_score,
            "own_population": self._team_population(0),
            "enemy_population": self._team_population(1),
            "events": list(self.events),
        }


_DEFAULT_CITIES = [
    City("Arcadia", 0, 0.16, 0.24, 18.0),
    City("Bastion", 0, 0.24, 0.68, 22.0),
    City("Caldera", 0, 0.38, 0.44, 14.0),
    City("Dawn", 0, 0.32, 0.82, 10.0),
    City("Erebus", 1, 0.68, 0.22, 16.0),
    City("Fang", 1, 0.78, 0.62, 21.0),
    City("Gorgon", 1, 0.58, 0.46, 15.0),
    City("Helix", 1, 0.88, 0.80, 12.0),
]

_DEFAULT_SILOS = [
    Silo(0, 0.22, 0.38),
    Silo(0, 0.28, 0.74),
    Silo(1, 0.72, 0.34),
    Silo(1, 0.74, 0.72),
]

_START_POP = {
    0: sum(city.population for city in _DEFAULT_CITIES if city.team == 0),
    1: sum(city.population for city in _DEFAULT_CITIES if city.team == 1),
}


class _FallbackDiscrete:
    def __init__(self, n: int):
        self.n = n

    def sample(self) -> int:
        return int(np.random.default_rng().integers(0, self.n))


class _FallbackBox:
    def __init__(self, *, low: float, high: float, shape: tuple[int, ...], dtype):
        self.low = low
        self.high = high
        self.shape = shape
        self.dtype = dtype


class _FallbackSpaces:
    Discrete = _FallbackDiscrete
    Box = _FallbackBox
