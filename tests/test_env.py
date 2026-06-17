from mad_py import MADEnv


def test_reset_observation_shape():
    env = MADEnv()
    obs, info = env.reset(seed=123)
    assert obs.shape == env.observation_space.shape
    assert info["defcon"] == 5


def test_launch_locked_until_defcon_one():
    env = MADEnv()
    env.reset(seed=1)
    launched = env.launch(team=0, enemy_city_offset=0)
    assert not launched
    assert len(env.missiles) == 0


def test_rollout_finishes():
    env = MADEnv(max_ticks=120, level_ticks=10)
    env.reset(seed=1)
    done = False
    steps = 0
    while not done:
        _, _, terminated, truncated, _ = env.step(3)
        done = terminated or truncated
        steps += 1
    assert steps <= 120
