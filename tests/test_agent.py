"""Tests for the GARC generalist agent.

Run:  python -m unittest discover -s tests -v

Includes negative controls: a no-op policy and a uniform-random policy
must score below the agent on the collector game, and the agent must
never get stuck repeating one action while the screen is frozen.
"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from garc_agent import GeneralistAgent
from garc_agent.env import MockCollector, MockReactor
from garc_agent.perception import Perceptor
from garc_agent.policy import GeneralistPolicy, Phase
from garc_agent.types import Action, Frame, GameBrief


def play(game_cls, policy_fn, seed=0, max_steps=5000):
    game = game_cls(seed=seed)
    frame = game.reset()
    score = 0.0
    steps = 0
    while True:
        action = policy_fn(frame, score)
        result = game.step(action)
        frame, score = result.frame, result.score
        steps += 1
        if result.done or steps >= max_steps:
            break
    return score, steps


def random_policy(brief, seed=0):
    rng = random.Random(seed)
    keys = list(brief.controls.keys())

    def fn(frame, score):
        return Action.press(rng.choice(keys)) if rng.random() < 0.8 else Action.none()

    return fn


def noop_policy(frame, score):
    return Action.none()


class TestPerception(unittest.TestCase):
    def test_frozen_detection(self):
        p = Perceptor()
        px = np.zeros((72, 96, 3), dtype=np.uint8)
        first = p.observe(Frame(pixels=px))
        second = p.observe(Frame(pixels=px))
        self.assertFalse(first.frozen)
        self.assertTrue(second.frozen)
        changed = px.copy()
        changed[10:20, 10:20] = 255
        third = p.observe(Frame(pixels=changed))
        self.assertFalse(third.frozen)
        self.assertGreater(third.motion.amount, 0.0)

    def test_motion_centroid_location(self):
        p = Perceptor()
        base = np.zeros((72, 96, 3), dtype=np.uint8)
        p.observe(Frame(pixels=base))
        moved = base.copy()
        moved[0:10, 80:96] = 255  # change at top-right
        out = p.observe(Frame(pixels=moved))
        self.assertGreater(out.motion.centroid_x, 0.7)
        self.assertLess(out.motion.centroid_y, 0.3)


class TestPolicy(unittest.TestCase):
    def test_probe_learns_moving_keys(self):
        game = MockCollector(seed=0)
        frame = game.reset()
        agent = GeneralistAgent(seed=0)
        agent.start_game(game.BRIEF)
        score = 0.0
        for _ in range(80):
            action = agent.act(frame, score)
            result = game.step(action)
            frame, score = result.frame, result.score
            if result.done:
                break
        mem = agent._policy.memory
        moving = [e.key for e in mem.moving_keys()]
        self.assertIn("right", moving)
        self.assertIn("up", moving)
        # "space" is a dash with no direction key: it must NOT count as
        # moving the game, because the hazard animates on its own.
        self.assertNotIn("space", moving)

    def test_no_stuck_repeat_when_frozen(self):
        """Negative control: identical frames must not yield the same
        action forever — the agent must switch to recovery."""
        brief = GameBrief(name="frozen", goal="none",
                          controls={"left": "l", "right": "r", "space": "j"})
        policy = GeneralistPolicy(brief, seed=0)
        px = np.zeros((72, 96, 3), dtype=np.uint8)
        perc = Perceptor()
        actions = []
        phases = set()
        for _ in range(60):
            perception = perc.observe(Frame(pixels=px))
            actions.append(policy.act(perception, 0.0))
            phases.add(policy.phase)
        keys = [tuple(sorted(a.keys)) for a in actions]
        # The agent must enter recovery at least once while stalled,
        # and its actions must vary instead of repeating one key.
        self.assertIn(Phase.RECOVER, phases)
        self.assertGreater(len(set(keys)), 2)

    def test_deterministic_same_seed(self):
        def run_once():
            game = MockCollector(seed=1)
            frame = game.reset()
            agent = GeneralistAgent(seed=7)
            agent.start_game(game.BRIEF)
            score, acts = 0.0, []
            for _ in range(50):
                a = agent.act(frame, score)
                acts.append(tuple(sorted(a.keys)))
                r = game.step(a)
                frame, score = r.frame, r.score
            return acts

        self.assertEqual(run_once(), run_once())


def agent_score(game_cls, seed=0):
    agent = GeneralistAgent(seed=seed)
    game = game_cls(seed=seed)
    frame = game.reset()
    agent.start_game(game.BRIEF)
    score = 0.0
    while True:
        action = agent.act(frame, score)
        r = game.step(action)
        frame, score = r.frame, r.score
        if r.done:
            break
    return score


class TestMockGames(unittest.TestCase):
    def test_agent_beats_noop_and_random_on_collector(self):
        seeds = (0, 1, 2)
        agent_scores = [agent_score(MockCollector, s) for s in seeds]
        noop_scores = [play(MockCollector, noop_policy, seed=s)[0] for s in seeds]
        rand_scores = [play(MockCollector,
                            random_policy(MockCollector.BRIEF, seed=s),
                            seed=s)[0] for s in seeds]
        agent_mean = sum(agent_scores) / len(agent_scores)
        rand_mean = sum(rand_scores) / len(rand_scores)
        self.assertGreater(agent_mean, 0.0,
                           f"agent scores {agent_scores} should be positive")
        self.assertGreater(agent_mean, max(noop_scores))
        self.assertGreater(agent_mean, rand_mean,
                           f"agent mean {agent_mean} should beat "
                           f"random mean {rand_mean} "
                           f"(agent {agent_scores}, random {rand_scores})")

    def test_agent_scores_on_reactor(self):
        seeds = (0, 1, 2)
        agent_scores = [agent_score(MockReactor, s) for s in seeds]
        noop_scores = [play(MockReactor, noop_policy, seed=s)[0] for s in seeds]
        agent_mean = sum(agent_scores) / len(agent_scores)
        self.assertGreater(agent_mean, max(noop_scores))
        self.assertGreater(agent_mean, 0.0)

    def test_time_budget_respected(self):
        agent = GeneralistAgent(seed=0)
        agent.start_game(MockCollector.BRIEF)
        self.assertGreater(agent.time_left_s(), 0.0)
        self.assertLessEqual(agent.time_left_s(), MockCollector.BRIEF.time_budget_s)


if __name__ == "__main__":
    unittest.main()
