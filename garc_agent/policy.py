"""Generic policy: probe, exploit, recover. No game-specific logic.

Phases, in order:
1. PROBE — for each control from the brief, hold it a few ticks and
   then release it a few ticks. A key only counts as "moving" if the
   screen moves *more while it is held than while it is released* —
   otherwise a game that animates on its own (a patrolling enemy, a
   blinking panel) would make every key, including no-ops, look
   effective. The key's direction is the drift of the motion centroid
   across the later hold ticks, when the set of moving objects is
   stable; the first hold tick is discarded because the centroid jumps
   when the player's sprite starts/stops moving.
2. EXPLOIT — repeat whatever just raised the score; otherwise sweep:
   hold each proven-moving key for a fixed window, cycling through
   them in angular order of their learned directions, so the agent
   traces a loop and covers the arena instead of grinding one
   direction against a wall. (An earlier version steered toward the
   motion centroid; it was dropped — the centroid mostly tracks the
   agent's own sprite, so it chases itself.)
3. RECOVER — when frames freeze or the score stagnates for too long,
   run an unstick sequence: release everything, then the opposite of
   the last move, then a jump/action key, then the strongest key.
   Never repeat the same action while stalled.

The policy is deterministic given the same frame stream, so runs are
reproducible — important when a 9-hour submission budget leaves no
room for debugging a flaky agent.
"""
from __future__ import annotations

import math
import random
from enum import Enum

from .memory import GameMemory
from .perception import Perception
from .types import Action, GameBrief

PROBE_HOLD_TICKS = 4
PROBE_RELEASE_TICKS = 3
SWEEP_TICKS = 8
STALL_FROZEN_LIMIT = 6
STAGNANT_LIMIT = 40


class Phase(Enum):
    PROBE = "probe"
    EXPLOIT = "exploit"
    RECOVER = "recover"


class GeneralistPolicy:
    def __init__(self, brief: GameBrief, seed: int = 0) -> None:
        self.brief = brief
        self.memory = GameMemory(
            brief=brief,
            probe_queue=list(brief.controls.keys()),
        )
        self.phase = Phase.PROBE
        self._rng = random.Random(seed)
        # Probe state.
        self._probe_key: str | None = None
        self._probe_stage: str = "hold"  # "hold" | "release"
        self._probe_stage_tick = 0
        self._probe_ticks_left = 0
        self._hold_motion = 0.0
        self._hold_motion_n = 0
        self._hold_drift_x = 0.0
        self._hold_drift_y = 0.0
        self._hold_drift_n = 0
        self._release_motion = 0.0
        self._release_motion_n = 0
        # Exploit state.
        self._sweep_order: list[str] = []
        self._sweep_idx = 0
        self._sweep_ticks_left = 0
        self._sweep_len = SWEEP_TICKS
        self._last_action = Action.none()
        self._recover_step = 0

    # -- public API -------------------------------------------------
    def act(self, perception: Perception, score: float) -> Action:
        mem = self.memory
        mem.note_step(self._last_action, perception.frozen, score)

        # Enter RECOVER only on transition: resetting the recover step
        # on every stalled tick would freeze the sequence on step 0.
        if self.phase != Phase.RECOVER and (
            mem.stall_streak >= STALL_FROZEN_LIMIT
            or (self.phase == Phase.EXPLOIT
                and mem.score_stagnant_steps >= STAGNANT_LIMIT)
        ):
            self.phase = Phase.RECOVER
            self._recover_step = 0

        if self.phase == Phase.PROBE:
            action = self._probe_step(perception)
        elif self.phase == Phase.RECOVER:
            action = self._recover_step_action(perception)
        else:
            action = self._exploit_step(perception)

        self._last_action = action
        return action

    # -- phases -----------------------------------------------------
    def _probe_step(self, perception: Perception) -> Action:
        mem = self.memory
        if self._probe_key is None:
            if not mem.probe_queue:
                self.phase = Phase.EXPLOIT
                self._build_sweep_order()
                return self._exploit_step(perception)
            self._probe_key = mem.probe_queue.pop(0)
            self._probe_stage = "hold"
            self._probe_stage_tick = 0
            self._probe_ticks_left = PROBE_HOLD_TICKS
            self._hold_motion = 0.0
            self._hold_motion_n = 0
            self._hold_drift_x = 0.0
            self._hold_drift_y = 0.0
            self._hold_drift_n = 0
            self._release_motion = 0.0
            self._release_motion_n = 0

        key = self._probe_key
        # One-tick observation lag: the motion visible on this call was
        # caused by the *previous* action. The first tick of a stage
        # still shows the previous stage's action, and the motion
        # centroid jumps when the sprite starts/stops moving, so the
        # first drift sample is discarded as well. Only later ticks
        # of a stage are attributed to that stage.
        self._probe_stage_tick += 1
        tick = self._probe_stage_tick
        if self._probe_stage == "hold":
            if tick >= 2:
                self._hold_motion += perception.motion.amount
                self._hold_motion_n += 1
            if tick >= 3:
                self._hold_drift_x += perception.motion.drift_x
                self._hold_drift_y += perception.motion.drift_y
                self._hold_drift_n += 1
            self._probe_ticks_left -= 1
            if self._probe_ticks_left == 0:
                self._probe_stage = "release"
                self._probe_stage_tick = 0
                self._probe_ticks_left = PROBE_RELEASE_TICKS
            return Action.press(key)

        # Release stage: measure the game's own background motion.
        if tick >= 2:
            self._release_motion += perception.motion.amount
            self._release_motion_n += 1
        self._probe_ticks_left -= 1
        if self._probe_ticks_left == 0:
            hold_mean = self._hold_motion / max(1, self._hold_motion_n)
            release_mean = self._release_motion / max(1, self._release_motion_n)
            drift_x = self._hold_drift_x / max(1, self._hold_drift_n)
            drift_y = self._hold_drift_y / max(1, self._hold_drift_n)
            mem.record_probe(key, hold_mean, drift_x, drift_y,
                             hold_mean - release_mean)
            self._probe_key = None
        return Action.none()

    def _build_sweep_order(self) -> None:
        """Order proven-moving keys by the angle of their direction,
        so a sweep traces a loop (up -> right -> down -> left)."""
        moving = self.memory.moving_keys()
        self._sweep_order = [
            e.key for e in sorted(
                moving,
                key=lambda e: math.atan2(e.direction_y, e.direction_x),
            )
        ]
        self._sweep_idx = 0
        self._sweep_ticks_left = 0

    def _exploit_step(self, perception: Perception) -> Action:
        mem = self.memory
        # Strongest signal available: repeat whatever just raised the score.
        if mem.score_stagnant_steps == 0 and mem.gain_action is not None:
            gain_keys = mem.gain_action.keys
            if gain_keys and self._sweep_order:
                try:
                    self._sweep_idx = self._sweep_order.index(next(iter(gain_keys)))
                except ValueError:
                    pass
                self._sweep_ticks_left = SWEEP_TICKS
            return mem.gain_action
        if not self._sweep_order:
            if mem.probe_queue:
                self.phase = Phase.PROBE
                return self._probe_step(perception)
            return Action.press(self._rng.choice(list(self.brief.controls.keys())))
        if self._sweep_ticks_left <= 0:
            self._sweep_idx = (self._sweep_idx + 1) % len(self._sweep_order)
            # Spiral: each leg a little longer than the last, so the
            # loop expands and covers new ground instead of retracing
            # the same small square.
            self._sweep_len = min(24, self._sweep_len + 2)
            self._sweep_ticks_left = self._sweep_len
        self._sweep_ticks_left -= 1
        return Action.press(self._sweep_order[self._sweep_idx])

    def _recover_step_action(self, perception: Perception) -> Action:
        mem = self.memory
        seq = [
            Action.none(),  # release everything
            self._opposite_of_last(),
            Action.press(*self._action_keys()),
            Action.press(self._strongest_key()),
        ]
        action = seq[min(self._recover_step, len(seq) - 1)]
        self._recover_step += 1
        if self._recover_step >= len(seq):
            self.phase = Phase.EXPLOIT
            mem.score_stagnant_steps = 0
            mem.stall_streak = 0
            self._sweep_ticks_left = 0
        return action

    # -- helpers ----------------------------------------------------
    _OPPOSITES = {
        "left": "right", "right": "left",
        "up": "down", "down": "up",
        "a": "d", "d": "a", "w": "s", "s": "w",
    }

    def _opposite_of_last(self) -> Action:
        keys = [self._OPPOSITES.get(k, k) for k in self._last_action.keys]
        return Action(keys=frozenset(keys)) if keys else Action.none()

    def _action_keys(self) -> list:
        # Generic "do something" keys from the brief (jump / interact).
        for cand in ("space", "enter", "e", "x", "z"):
            if cand in self.brief.controls:
                return [cand]
        return [self._strongest_key()]

    def _strongest_key(self) -> str:
        moving = self.memory.moving_keys()
        if moving:
            return moving[0].key
        keys = list(self.brief.controls.keys())
        return keys[0] if keys else "space"
