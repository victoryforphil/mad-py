# mad-py

`mad-py` is a compact DEFCON-inspired simulator for reinforcement-learning research. It is not DEFCON and does not use Introversion assets or code. It borrows the research-friendly ideas from DEFCON: escalation timing, partial observability, fixed arsenals, silo defense/offense tradeoffs, missile timing, and casualty-based scoring.

The project follows the spirit of Puffer.ai/PufferLib environments: small deterministic game logic, a Gymnasium-compatible API, fast headless rollouts, and a local visual mode for debugging policies.

## Features

- Gymnasium `Env` API for single-agent experiments.
- DEFCON 5 to 1 countdown with nuclear launch lockout before DEFCON 1.
- Silo states: `defense` intercepts incoming missiles, `launch` can fire but cannot defend.
- Fixed cities, populations, silos, radar ranges, and missile flight paths.
- Score modes: `default`, `survivor`, and `genocide`.
- Basic pygame viewer with keyboard interaction.
- Heuristic opponent for smoke tests and baseline rollouts.

## Install

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
```

## Run

Headless random rollout:

```bash
mad-py rollout --episodes 3
```

Interactive viewer:

```bash
mad-py play
```

Controls:

- `Space`: hold
- `D`: set own silos to defense
- `L`: set own silos to launch mode
- `1` to `4`: launch at enemy city 1 to 4 when DEFCON reaches 1
- `R`: reset
- `Esc`: quit

## RL API

```python
from mad_py import MADEnv

env = MADEnv(score_mode="default")
obs, info = env.reset(seed=1)
done = False

while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated
```

Action space:

- `0`: hold
- `1`: set silos to defense
- `2`: set silos to launch mode
- `3..6`: launch at enemy city index `0..3`

The environment is intentionally small so it can be ported to PufferLib Ocean C later if training speed becomes the bottleneck.

## Research Notes

The provided DEFCON API report drove these initial mechanics:

- Escalation phases gate deployment and nuclear launch authorization.
- Silo state transitions force a real offensive/defensive opportunity cost.
- Missile trajectories are visible only when inside radar range, approximating fog of war.
- Reward functions change the optimal strategy: balanced defense/offense, survival, or pure damage maximization.

Good next extensions are naval units, submarines with active/passive sonar, bomber launch timing, diplomacy, and multi-agent PettingZoo/PufferLib bindings.
