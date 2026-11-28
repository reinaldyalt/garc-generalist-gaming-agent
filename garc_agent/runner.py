"""Local runner: play the agent against every mock game.

Usage:
    python -m garc_agent.runner [--seed N] [--games mock-collector,mock-reactor]

Prints a score table and writes it to runs/local_results.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from .agent import GeneralistAgent
from .env import MOCK_GAMES


def run(seed: int = 0, games: list | None = None) -> list[dict]:
    agent = GeneralistAgent(seed=seed)
    results = []
    for game_cls in MOCK_GAMES:
        if games and game_cls.NAME not in games:
            continue
        game = game_cls(seed=seed)
        frame = game.reset()
        agent.start_game(game.BRIEF)
        score = 0.0
        steps = 0
        while True:
            action = agent.act(frame, score)
            result = game.step(action)
            frame, score = result.frame, result.score
            steps += 1
            if result.done or steps > 5000:
                break
        entry = agent.end_game(score)
        entry["seed"] = seed
        results.append(entry)
        print(f"{entry['game']:>16}  score={entry['score']:>6.1f}  "
              f"steps={entry['steps']:>4}  frozen={entry['frozen_frames']:>3}  "
              f"keys={','.join(entry['moving_keys'])}  {entry['elapsed_s']}s")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--games", default="")
    args = ap.parse_args()
    games = [g for g in args.games.split(",") if g] or None
    t0 = time.time()
    results = run(seed=args.seed, games=games)
    out_dir = os.path.join(os.path.dirname(__file__), "..", "runs")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "local_results.json"), "w") as f:
        json.dump({"seed": args.seed, "results": results,
                   "elapsed_s": round(time.time() - t0, 2)}, f, indent=2)
    print(f"results written to runs/local_results.json "
          f"({round(time.time() - t0, 2)}s)")


if __name__ == "__main__":
    main()
