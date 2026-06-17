from __future__ import annotations

from dataclasses import dataclass


@dataclass
class City:
    name: str
    team: int
    x: float
    y: float
    population: float


@dataclass
class Silo:
    team: int
    x: float
    y: float
    ammo: int = 4
    mode: str = "defense"
    reload: int = 0


@dataclass
class Missile:
    team: int
    source_x: float
    source_y: float
    target_city: int
    x: float
    y: float
    progress: float = 0.0
    intercepted: bool = False
