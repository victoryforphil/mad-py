from __future__ import annotations

import argparse

from mad_py.env import MADEnv


def main() -> None:
    parser = argparse.ArgumentParser(prog="mad-py")
    subparsers = parser.add_subparsers(dest="command", required=True)

    play_parser = subparsers.add_parser("play")
    play_parser.add_argument("--score-mode", default="default", choices=["default", "survivor", "genocide"])

    rollout_parser = subparsers.add_parser("rollout")
    rollout_parser.add_argument("--episodes", type=int, default=1)
    rollout_parser.add_argument("--score-mode", default="default", choices=["default", "survivor", "genocide"])

    args = parser.parse_args()
    if args.command == "play":
        play(args.score_mode)
    elif args.command == "rollout":
        rollout(args.episodes, args.score_mode)


def play(score_mode: str) -> None:
    import pygame

    env = MADEnv(score_mode=score_mode, render_mode="human")
    env.reset(seed=1)
    env.render()
    running = True
    action = 0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    env.reset(seed=1)
                elif event.key == pygame.K_SPACE:
                    action = 0
                elif event.key == pygame.K_d:
                    action = 1
                elif event.key == pygame.K_l:
                    action = 2
                elif pygame.K_1 <= event.key <= pygame.K_4:
                    action = 3 + (event.key - pygame.K_1)

        _, _, terminated, truncated, _ = env.step(action)
        action = 0
        if terminated or truncated:
            env.reset(seed=1)
        env.render()

    env.close()


def rollout(episodes: int, score_mode: str) -> None:
    env = MADEnv(score_mode=score_mode)
    for episode in range(episodes):
        _, _ = env.reset(seed=episode)
        total_reward = 0.0
        done = False
        while not done:
            _, reward, terminated, truncated, info = env.step(env.action_space.sample())
            total_reward += reward
            done = terminated or truncated
        print(
            f"episode={episode} reward={total_reward:.2f} score={info['score']:.2f} "
            f"own={info['own_population']:.1f} enemy={info['enemy_population']:.1f}"
        )


if __name__ == "__main__":
    main()
