"""Shared types for the GARC generalist gaming agent.

The competition hands the agent raw screen frames plus a short brief
(goal + controls) per game, and expects mouse-and-keyboard actions back.
These types are the whole contract between perception, policy and the
environment — they deliberately do not assume anything about a specific
game: no game IDs, no sprite names, no fixed key layout.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Optional

import numpy as np


@dataclass(frozen=True)
class Frame:
    """One raw screen frame, as the competition delivers it."""

    pixels: np.ndarray  # (H, W, 3) uint8 RGB
    t: float = 0.0  # seconds since the game started

    def __post_init__(self) -> None:
        if self.pixels.ndim != 3 or self.pixels.shape[2] != 3:
            raise ValueError("Frame.pixels must be (H, W, 3)")
        if self.pixels.dtype != np.uint8:
            raise ValueError("Frame.pixels must be uint8")

    @property
    def shape(self):
        return self.pixels.shape


@dataclass(frozen=True)
class Action:
    """One atomic mouse-and-keyboard action for a single tick.

    `keys` holds currently pressed keys (e.g. "up", "left", "space",
    "a", "mouse_left"). `mouse_dx`/`mouse_dy` are relative mouse moves
    in pixels. `wait_ms` pauses before the next observation.
    """

    keys: FrozenSet[str] = frozenset()
    mouse_dx: int = 0
    mouse_dy: int = 0
    wait_ms: int = 0

    @classmethod
    def none(cls) -> "Action":
        return cls()

    @classmethod
    def press(cls, *keys: str) -> "Action":
        return cls(keys=frozenset(keys))


@dataclass
class GameBrief:
    """The short brief the competition gives per game."""

    name: str
    goal: str
    controls: Dict[str, str]  # key -> effect, e.g. {"up": "move up"}
    genre: str = "unknown"
    time_budget_s: float = 300.0


@dataclass
class StepResult:
    """What the environment returns after one action."""

    frame: Frame
    score: float
    done: bool
    info: Dict[str, object] = field(default_factory=dict)
