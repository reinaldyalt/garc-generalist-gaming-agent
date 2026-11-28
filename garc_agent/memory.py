"""Per-game episodic memory.

The agent meets each game once, with no prior knowledge of its rules.
Memory records what it has *observed* — which keys moved the screen,
in which direction, and when the game stopped responding — so the
policy can stop probing and start exploiting, and can recognise a
stall it has already seen. Everything is learned from frames, never
assumed from the game's name or genre.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from .types import Action, GameBrief


@dataclass
class KeyEffect:
    """Observed effect of holding one key for a probe window."""

    key: str
    motion_amount: float
    direction_x: float  # -1 (left) .. 1 (right)
    direction_y: float  # -1 (up) .. 1 (down)
    effect: float = 0.0  # motion while held minus motion while released
    probes: int = 1


@dataclass
class GameMemory:
    brief: GameBrief
    key_effects: Dict[str, KeyEffect] = field(default_factory=dict)
    action_history: Deque[Action] = field(default_factory=lambda: deque(maxlen=64))
    stall_streak: int = 0  # consecutive frozen frames
    frozen_frames: int = 0
    steps: int = 0
    last_score: float = 0.0
    best_score: float = float("-inf")
    score_stagnant_steps: int = 0
    probe_queue: List[str] = field(default_factory=list)
    probe_results: List[Tuple[str, float]] = field(default_factory=list)
    gain_action: Optional[Action] = None  # action that last raised the score

    def record_probe(self, key: str, motion_amount: float,
                     direction_x: float, direction_y: float,
                     effect: float) -> None:
        eff = KeyEffect(
            key=key,
            motion_amount=motion_amount,
            direction_x=direction_x,
            direction_y=direction_y,
            effect=max(0.0, effect),
        )
        old = self.key_effects.get(key)
        if old is not None:
            n = old.probes + 1
            eff = KeyEffect(
                key=key,
                motion_amount=(old.motion_amount * old.probes + eff.motion_amount) / n,
                direction_x=(old.direction_x * old.probes + eff.direction_x) / n,
                direction_y=(old.direction_y * old.probes + eff.direction_y) / n,
                effect=(old.effect * old.probes + eff.effect) / n,
                probes=n,
            )
        self.key_effects[key] = eff
        self.probe_results.append((key, motion_amount))

    def moving_keys(self, min_effect: float = 0.002) -> List[KeyEffect]:
        """Keys proven to move the screen *themselves*.

        The effect is motion while the key is held minus motion while
        it is released, so keys that merely coincide with a game that
        animates on its own (a patrolling enemy, a blinking panel) do
        not count as moving the game.
        """
        return sorted(
            (e for e in self.key_effects.values() if e.effect >= min_effect),
            key=lambda e: -e.effect,
        )

    def note_step(self, action: Action, frozen: bool, score: float) -> None:
        self.steps += 1
        self.action_history.append(action)
        if frozen:
            self.frozen_frames += 1
            self.stall_streak += 1
        else:
            self.stall_streak = 0
        if score > self.best_score:
            self.best_score = score
        if score > self.last_score and action.keys:
            self.gain_action = action
        if score <= self.last_score:
            self.score_stagnant_steps += 1
        else:
            self.score_stagnant_steps = 0
        self.last_score = score
