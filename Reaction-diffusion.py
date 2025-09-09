import sys
import math
import time
from dataclasses import dataclass

import numpy as np
import pygame


# -----------------------------
# Gray–Scott model simulation
# -----------------------------


@dataclass
class SliderConfig:
    label: str
    min_value: float
    max_value: float
    initial_value: float
    position: tuple  # (x, y)
    size: tuple  # (width, height)


class Slider:
    def __init__(self, config: SliderConfig, font: pygame.font.Font):
        self.label = config.label
        self.min_value = config.min_value
        self.max_value = config.max_value
        self.value = float(np.clip(config.initial_value, self.min_value, self.max_value))
        self.x, self.y = config.position
        self.width, self.height = config.size
        self.dragging = False
        self.font = font

        # Visuals
        self.track_color = (200, 200, 200)
        self.knob_color = (40, 120, 220)
        self.knob_radius = max(8, self.height // 2)

    def rect(self) -> pygame.Rect:
        return pygame.Rect(self.x, self.y, self.width, self.height)

    def _value_to_pixel(self, value: float) -> int:
        t = (value - self.min_value) / (self.max_value - self.min_value)
        t = float(np.clip(t, 0.0, 1.0))
        return int(self.x + t * self.width)

    def _pixel_to_value(self, px: int) -> float:
        t = (px - self.x) / max(1, self.width)
        t = float(np.clip(t, 0.0, 1.0))
        return self.min_value + t * (self.max_value - self.min_value)

    def handle_event(self, event: pygame.event.Event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect().collidepoint(event.pos):
                self.dragging = True
                self.value = self._pixel_to_value(event.pos[0])
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.value = self._pixel_to_value(event.pos[0])

    def draw(self, surface: pygame.Surface):
        # Track
        pygame.draw.rect(surface, self.track_color, self.rect(), border_radius=self.height // 2)

        # Knob
        knob_x = self._value_to_pixel(self.value)
        knob_y = self.y + self.height // 2
        pygame.draw.circle(surface, self.knob_color, (knob_x, knob_y), self.knob_radius)

        # Label and value
        label_surface = self.font.render(f"{self.label}", True, (30, 30, 30))
        value_surface = self.font.render(f"{self.value:.5f}", True, (30, 30, 30))

        surface.blit(label_surface, (self.x, self.y - self.font.get_height() - 2))
        surface.blit(value_surface, (self.x + self.width - value_surface.get_width(), self.y - self.font.get_height() - 2))


class GrayScottSimulator:
    def __init__(self, grid_size: int = 256, du: float = 0.16, dv: float = 0.08):
        self.grid_size = grid_size
        self.du = np.float32(du)
        self.dv = np.float32(dv)
        self.feed = np.float32(0.037)
        self.kill = np.float32(0.06)
        self.time_step = np.float32(1.0)

        self.u = np.ones((grid_size, grid_size), dtype=np.float32)
        self.v = np.zeros((grid_size, grid_size), dtype=np.float32)

        self._seed_initial_pattern()

    def _seed_initial_pattern(self):
        g = self.grid_size
        r = g // 12
        cx, cy = g // 2, g // 2
        self.v[cy - r:cy + r, cx - r:cx + r] = 1.0
        self.u[cy - r:cy + r, cx - r:cx + r] = 0.0

        # Small noise to break symmetry
        noise = (np.random.rand(g, g).astype(np.float32) - 0.5) * 0.02
        self.u = np.clip(self.u + noise, 0.0, 1.0)
        self.v = np.clip(self.v - noise, 0.0, 1.0)

    def reset(self):
        self.u.fill(1.0)
        self.v.fill(0.0)
        self._seed_initial_pattern()

    @staticmethod
    def _laplacian(a: np.ndarray) -> np.ndarray:
        # Periodic boundary via np.roll
        return (
            -4.0 * a
            + np.roll(a, 1, axis=0)
            + np.roll(a, -1, axis=0)
            + np.roll(a, 1, axis=1)
            + np.roll(a, -1, axis=1)
        )

    def step(self, num_steps: int = 1):
        for _ in range(num_steps):
            u = self.u
            v = self.v

            uvv = u * v * v
            lu = self._laplacian(u)
            lv = self._laplacian(v)

            du = self.du * lu - uvv + self.feed * (1.0 - u)
            dv = self.dv * lv + uvv - (self.feed + self.kill) * v

            self.u = np.clip(u + du * self.time_step, 0.0, 1.0)
            self.v = np.clip(v + dv * self.time_step, 0.0, 1.0)

    def set_parameters(self, feed: float, kill: float):
        self.feed = np.float32(feed)
        self.kill = np.float32(kill)

    def paint_v(self, cx: int, cy: int, radius: int = 5, amount: float = 0.5):
        g = self.grid_size
        x0 = max(0, cx - radius)
        x1 = min(g, cx + radius + 1)
        y0 = max(0, cy - radius)
        y1 = min(g, cy + radius + 1)
        if x0 >= x1 or y0 >= y1:
            return

        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
        mask = mask.astype(np.float32)

        self.v[y0:y1, x0:x1] = np.clip(self.v[y0:y1, x0:x1] + amount * mask, 0.0, 1.0)
        self.u[y0:y1, x0:x1] = np.clip(self.u[y0:y1, x0:x1] - amount * mask, 0.0, 1.0)


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Gray–Scott Reaction-Diffusion (F, k sliders; paint with mouse)")

        # Simulation/grid config
        self.grid_size = 256
        self.scale = 2  # display scale
        self.display_size = self.grid_size * self.scale
        self.slider_area_height = 120

        # Window
        self.screen = pygame.display.set_mode((self.display_size, self.display_size + self.slider_area_height))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 18)
        self.small_font = pygame.font.SysFont("consolas", 14)

        # Simulation
        self.sim = GrayScottSimulator(grid_size=self.grid_size)

        # Sliders
        margin = 20
        slider_width = self.display_size - margin * 2
        slider_height = 16
        slider_y1 = self.display_size + 30
        slider_y2 = slider_y1 + 40

        self.slider_feed = Slider(
            SliderConfig(
                label="Feed (F)",
                min_value=0.0,
                max_value=0.1,
                initial_value=float(self.sim.feed),
                position=(margin, slider_y1),
                size=(slider_width, slider_height),
            ),
            self.font,
        )
        self.slider_kill = Slider(
            SliderConfig(
                label="Kill (k)",
                min_value=0.0,
                max_value=0.1,
                initial_value=float(self.sim.kill),
                position=(margin, slider_y2),
                size=(slider_width, slider_height),
            ),
            self.font,
        )

        # Interaction
        self.paused = False
        self.steps_per_frame = 1
        self.brush_radius = 5
        self.paint_amount = 0.5

    def run(self):
        running = True
        last_fps_update = time.time()
        fps_value = 0
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif event.key == pygame.K_r:
                        self.sim.reset()
                    elif event.key == pygame.K_s:
                        pygame.image.save(self._render_surface(), "final_pattern.png")
                    elif event.key == pygame.K_LEFT:
                        self.steps_per_frame = max(1, self.steps_per_frame - 1)
                    elif event.key == pygame.K_RIGHT:
                        self.steps_per_frame = min(10, self.steps_per_frame + 1)
                    elif event.key == pygame.K_DOWN:
                        self.brush_radius = max(1, self.brush_radius - 1)
                    elif event.key == pygame.K_UP:
                        self.brush_radius = min(40, self.brush_radius + 1)

                # Sliders handle their own events
                self.slider_feed.handle_event(event)
                self.slider_kill.handle_event(event)

            # Update parameters from sliders
            self.sim.set_parameters(feed=self.slider_feed.value, kill=self.slider_kill.value)

            # Paint when mouse is down over the simulation area
            mouse_buttons = pygame.mouse.get_pressed(num_buttons=3)
            if mouse_buttons[0]:  # left button paints V
                mx, my = pygame.mouse.get_pos()
                if my < self.display_size:
                    gx = int(mx / self.scale)
                    gy = int(my / self.scale)
                    self.sim.paint_v(gx, gy, radius=self.brush_radius, amount=self.paint_amount)

            if not self.paused:
                self.sim.step(self.steps_per_frame)

            # Draw
            self.screen.fill((20, 20, 20))
            sim_surface = self._render_surface()
            self.screen.blit(sim_surface, (0, 0))

            # Sliders and UI
            self.slider_feed.draw(self.screen)
            self.slider_kill.draw(self.screen)
            self._draw_hud(fps_value)

            pygame.display.flip()
            fps = self.clock.get_fps()
            self.clock.tick(60)

            now = time.time()
            if now - last_fps_update > 0.25:
                fps_value = int(fps)
                last_fps_update = now

        pygame.quit()

    def _draw_hud(self, fps_value: int):
        hud_lines = [
            f"FPS: {fps_value}",
            f"Steps/frame: {self.steps_per_frame}  (Left/Right)",
            f"Brush radius: {self.brush_radius}  (Up/Down)",
            f"Space: pause, R: reset, S: save image",
        ]
        for i, line in enumerate(hud_lines):
            text_surf = self.small_font.render(line, True, (230, 230, 230))
            self.screen.blit(text_surf, (10, self.display_size + 80 + i * 18))

    def _render_surface(self) -> pygame.Surface:
        # Map V concentration to grayscale image
        v = self.sim.v
        img = (np.clip(v, 0.0, 1.0) * 255.0).astype(np.uint8)
        rgb = np.dstack([img, img, img])  # (H, W, 3)
        surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))  # (W, H, 3)
        if self.scale != 1:
            surf = pygame.transform.smoothscale(surf, (self.display_size, self.display_size))
        return surf


def main():
    app = App()
    app.run()


if __name__ == "__main__":
    main()


