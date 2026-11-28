"""Generalist agent: one class, any game.

`GeneralistAgent` owns a perceptor and a policy per game and enforces
the competition's wall-clock discipline: a fixed time slice per game,
tracked from the first frame, so a single stuck game can never eat the
whole submission budget. It keeps no state between games except the
aggregate run log — each game is met fresh, exactly as the competition
requires (4 practice games known, 28 hidden).
"""
from __future__ import annotations

import time

from .memory import GameMemory
from .perception import Perceptor
from .policy import GeneralistPolicy, Phase
from .types import Action, Frame, GameBrief


class GeneralistAgent:
    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self._perceptor: Perceptor | None = None
        self._policy: GeneralistPolicy | None = None
        self._brief: GameBrief | None = None
        self._started_at: float = 0.0
        self.run_log: list[dict] = []

    def start_game(self, brief: GameBrief) -> None:
        self._brief = brief
        self._perceptor = Perceptor()
        self._policy = GeneralistPolicy(brief, seed=self.seed)
        self._started_at = time.monotonic()

    def time_left_s(self) -> float:
        if self._brief is None:
            return 0.0
        return max(0.0, self._brief.time_budget_s - (time.monotonic() - self._started_at))

    def act(self, frame: Frame, score: float) -> Action:
        assert self._perceptor is not None and self._policy is not None
        perception = self._perceptor.observe(frame)
        return self._policy.act(perception, score)

    def end_game(self, final_score: float) -> dict:
        assert self._policy is not None and self._brief is not None
        mem: GameMemory = self._policy.memory
        entry = {
            "game": self._brief.name,
            "genre": self._brief.genre,
            "score": final_score,
            "steps": mem.steps,
            "frozen_frames": mem.frozen_frames,
            "moving_keys": [e.key for e in mem.moving_keys()],
            "phase": self._policy.phase.value,
            "elapsed_s": round(time.monotonic() - self._started_at, 2),
        }
        self.run_log.append(entry)
        return entry

    @property
    def phase(self) -> Phase | None:
        return self._policy.phase if self._policy else None
