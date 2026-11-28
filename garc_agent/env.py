"""Mock games: headless stand-ins for real browser games.

Real competition games are not available locally (4 practice games
ship with the competition data; the other 28 are hidden), so the agent
is developed and tested against two deterministic mock games rendered
with NumPy — no display, no browser, no network needed:

1. MockCollector — a platformer-like arena: move with arrow keys /
   WASD, collect dots (+1), avoid a patrolling hazard (-1, respawn).
   Tests steering toward a moving target.
2. MockReactor — a reaction panel: the screen shows one highlighted
   key; press it to score (+1), wrong key costs a little. Tests the
   probe phase: the agent must learn which keys do anything before it
   can score.

Both expose the same interface the competition harness will use:
`brief`, `reset() -> Frame`, `step(action) -> StepResult`.
"""
from __future__ import annotations

import random

import numpy as np

from .types import Action, Frame, GameBrief, StepResult

W, H = 96, 72


def _canvas() -> np.ndarray:
    return np.zeros((H, W, 3), dtype=np.uint8)


def _rect(img: np.ndarray, x: int, y: int, w: int, h: int, color) -> None:
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    img[y0:y1, x0:x1] = color


class MockCollector:
    """Collect dots, avoid the hazard."""

    NAME = "mock-collector"
    BRIEF = GameBrief(
        name=NAME,
        goal="Collect the yellow dots. Avoid the red hazard.",
        controls={
            "up": "move up", "down": "move down",
            "left": "move left", "right": "move right",
            "space": "dash",
        },
        genre="platformer",
        time_budget_s=120.0,
    )

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.px = self.py = 0
        self.score = 0.0
        self.t = 0.0
        self.dots: list[list[int]] = []
        self.hazard = [0, 0]
        self.hazard_dir = 1
        self.done = False

    def reset(self) -> Frame:
        self.px, self.py = W // 2, H // 2
        self.score, self.t = 0.0, 0.0
        self.dots = [[self.rng.randrange(4, W - 4), self.rng.randrange(4, H - 4)]
                     for _ in range(5)]
        self.hazard = [10, 10]
        self.hazard_dir = 1
        self.done = False
        return self._render()

    def _render(self) -> Frame:
        img = _canvas()
        img[:] = (24, 24, 40)
        for dx, dy in self.dots:
            _rect(img, dx - 2, dy - 2, 5, 5, (255, 220, 0))
        hx, hy = self.hazard
        _rect(img, hx - 3, hy - 3, 7, 7, (255, 40, 40))
        _rect(img, self.px - 3, self.py - 3, 7, 7, (80, 200, 255))
        return Frame(pixels=img, t=self.t)

    def step(self, action: Action) -> StepResult:
        if self.done:
            return StepResult(self._render(), self.score, True)
        step = 3 if "space" in action.keys else 2
        if "up" in action.keys or "w" in action.keys:
            self.py -= step
        if "down" in action.keys or "s" in action.keys:
            self.py += step
        if "left" in action.keys or "a" in action.keys:
            self.px -= step
        if "right" in action.keys or "d" in action.keys:
            self.px += step
        self.px = max(3, min(W - 4, self.px))
        self.py = max(3, min(H - 4, self.py))
        self.t += 0.05
        # Hazard patrols horizontally.
        self.hazard[0] += 2 * self.hazard_dir
        if self.hazard[0] >= W - 5 or self.hazard[0] <= 5:
            self.hazard_dir *= -1
        for dot in list(self.dots):
            if abs(dot[0] - self.px) <= 4 and abs(dot[1] - self.py) <= 4:
                self.score += 1
                self.dots.remove(dot)
                self.dots.append([self.rng.randrange(4, W - 4),
                                  self.rng.randrange(4, H - 4)])
        if abs(self.hazard[0] - self.px) <= 5 and abs(self.hazard[1] - self.py) <= 5:
            self.score -= 1
            self.px, self.py = W // 2, H // 2
        if self.t >= 30.0:
            self.done = True
        return StepResult(self._render(), self.score, self.done)


class MockReactor:
    """Press the highlighted key."""

    NAME = "mock-reactor"
    KEYS = ["up", "down", "left", "right"]
    COLORS = {
        "up": (255, 80, 80), "down": (80, 255, 80),
        "left": (80, 120, 255), "right": (255, 220, 0),
    }
    BRIEF = GameBrief(
        name=NAME,
        goal="Press the key shown by the highlighted panel.",
        controls={k: f"select {k}" for k in KEYS},
        genre="puzzle",
        time_budget_s=120.0,
    )

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.target = "up"
        self.score = 0.0
        self.t = 0.0
        self.done = False
        self.rounds = 0

    def reset(self) -> Frame:
        self.score, self.t, self.rounds = 0.0, 0.0, 0
        self.target = self.rng.choice(self.KEYS)
        self.done = False
        return self._render()

    def _render(self) -> Frame:
        img = _canvas()
        img[:] = (16, 16, 24)
        # Four panels, left to right; the target panel is lit.
        for i, key in enumerate(self.KEYS):
            x = 8 + i * 22
            color = self.COLORS[key] if key == self.target else (60, 60, 70)
            _rect(img, x, 26, 18, 20, color)
        return Frame(pixels=img, t=self.t)

    def step(self, action: Action) -> StepResult:
        if self.done:
            return StepResult(self._render(), self.score, True)
        self.t += 0.05
        pressed = [k for k in action.keys if k in self.KEYS]
        if pressed:
            self.rounds += 1
            if self.target in pressed:
                self.score += 1
            else:
                self.score -= 0.1
            self.target = self.rng.choice(self.KEYS)
        if self.rounds >= 60:
            self.done = True
        return StepResult(self._render(), self.score, self.done)


MOCK_GAMES = [MockCollector, MockReactor]
