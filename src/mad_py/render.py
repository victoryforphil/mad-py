from __future__ import annotations

import pygame


class Viewer:
    def __init__(self, width: int = 1000, height: int = 620):
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("mad-py")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 18)

    def render(self, env):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                env.close()

        self.screen.fill((5, 10, 20))
        self._grid()
        self._silos(env)
        self._cities(env)
        self._missiles(env)
        self._hud(env)
        pygame.display.flip()
        self.clock.tick(30)
        return None

    def close(self):
        pygame.quit()

    def _point(self, x: float, y: float) -> tuple[int, int]:
        return int(x * self.width), int(y * self.height)

    def _grid(self):
        color = (20, 45, 70)
        for x in range(0, self.width, 80):
            pygame.draw.line(self.screen, color, (x, 0), (x, self.height), 1)
        for y in range(0, self.height, 80):
            pygame.draw.line(self.screen, color, (0, y), (self.width, y), 1)
        pygame.draw.line(self.screen, (60, 110, 140), (self.width // 2, 0), (self.width // 2, self.height), 2)

    def _cities(self, env):
        for city in env.cities:
            color = (80, 190, 255) if city.team == 0 else (255, 90, 80)
            pos = self._point(city.x, city.y)
            radius = max(5, int(city.population / 2.5))
            pygame.draw.circle(self.screen, color, pos, radius, 1)
            label = self.font.render(f"{city.name} {city.population:.0f}M", True, color)
            self.screen.blit(label, (pos[0] + 10, pos[1] - 8))

    def _silos(self, env):
        for silo in env.silos:
            color = (80, 220, 130) if silo.team == 0 else (255, 160, 70)
            pos = self._point(silo.x, silo.y)
            pygame.draw.circle(self.screen, (35, 70, 90), pos, 99, 1)
            pygame.draw.rect(self.screen, color, (pos[0] - 7, pos[1] - 7, 14, 14), 1)
            label = self.font.render(f"{silo.mode[0].upper()} {silo.ammo}", True, color)
            self.screen.blit(label, (pos[0] + 10, pos[1] + 8))

    def _missiles(self, env):
        for missile in env.missiles:
            color = (130, 220, 255) if missile.team == 0 else (255, 70, 70)
            pygame.draw.line(
                self.screen,
                (45, 60, 80),
                self._point(missile.source_x, missile.source_y),
                self._point(env.cities[missile.target_city].x, env.cities[missile.target_city].y),
                1,
            )
            pygame.draw.circle(self.screen, color, self._point(missile.x, missile.y), 4)

    def _hud(self, env):
        lines = [
            f"DEFCON {env.defcon}  tick {env.tick}/{env.max_ticks}  mode {env.score_mode}",
            f"blue {env._team_population(0):.1f}M  red {env._team_population(1):.1f}M  score {env.last_score:.1f}",
            "space hold | D defense | L launch mode | 1-4 fire | R reset | esc quit",
        ]
        for idx, line in enumerate(lines):
            text = self.font.render(line, True, (190, 230, 230))
            self.screen.blit(text, (16, 14 + idx * 22))
        for idx, line in enumerate(env.events[-4:]):
            text = self.font.render(line, True, (250, 220, 120))
            self.screen.blit(text, (16, self.height - 96 + idx * 22))
