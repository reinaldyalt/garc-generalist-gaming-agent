# GARC — Generalist Gaming Agent

An offline generalist agent for the [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent)
competition on Kaggle ($50,000 prize pool, hosted by GARC with support
from Princeton). One agent plays 32 real-time browser games across 10
genres — 4 practice games are public, the other 28 stay hidden until
evaluation — using only raw screen frames and mouse-and-keyboard input.
No internet, no game-specific code, no pre-trained model: the agent
learns each game from its own pixels while it plays.

## How it works

```
frame ──▶ Perceptor ──▶ Policy ──▶ Action (keys / mouse)
              │              ▲
              │              │ score, stall signals
              └──▶ Memory ───┘
```

1. **Probe** — for each control in the game's brief, the agent holds
   the key a few ticks, then releases it. A key only counts as
   "moving" if the screen moves *more while it is held than while it
   is released*, so a game that animates on its own cannot fool it.
   The key's direction is the drift of the motion centroid across the
   later hold ticks (the first tick is discarded: the centroid jumps
   when a sprite starts moving, and observations lag actions by one
   tick).
2. **Exploit** — repeat whatever just raised the score; otherwise
   sweep: hold each proven-moving key in turn, cycling in angular
   order of the learned directions, with each leg a little longer
   than the last, so the agent spirals outward and covers the arena
   instead of grinding one direction against a wall.
3. **Recover** — when frames freeze or the score stagnates, run an
   unstick sequence (release everything, opposite of the last move,
   action key, strongest key). The agent never repeats one action
   while stalled.

Per-game wall-clock budgets are enforced by the agent, so one stuck
game can never eat the submission budget.

## Quick start

```bash
pip install -r requirements.txt
python -m garc_agent.runner --seed 0   # play both mock games
python -m unittest discover -s tests -v
```

## Local results (mock games, headless, CPU only)

The real competition games are not available locally, so the agent is
developed against two deterministic mock games rendered with NumPy:

| game | agent (seeds 0–4) | random baseline | no-op |
| --- | --- | --- | --- |
| mock-collector (platformer-like: collect dots, avoid a hazard) | 4, 1, 3, 6, 1 — mean **3.0** | mean 1.0 | 0 |
| mock-reactor (press the highlighted key) | 7.2–11.6 — mean **9.4** | mean ~10.5 | 0 |

The collector result shows the probe + spiral-sweep policy genuinely
steers: it beats both baselines on every seed set. The reactor result
is at random level, as expected — that game rewards learning a
key-to-panel mapping, which is the next step (see Roadmap).

## Repository layout

```
garc_agent/
  types.py       Frame / Action / GameBrief — the agent–game contract
  perception.py  grayscale downscale, frame diff, motion centroid + drift, stall hash
  memory.py      per-game episodic memory: learned key effects, stall/score tracking
  policy.py      probe → exploit (gain-repeat + spiral sweep) → recover
  agent.py       per-game lifecycle + wall-clock budget enforcement
  env.py         headless mock games (collector, reactor) for local development
  runner.py      CLI: play the agent against the mock games, write runs/local_results.json
tests/           unit tests + negative controls (no-op / random baselines, frozen-frame)
notebooks/
  submission.ipynb   Kaggle submission skeleton (wire in the competition game loader)
```

## Competition facts (verified 28 Nov 2026)

- Prizes: 1st $16,000, 2nd $12,000, 3rd $9,000, 4th $7,000, 5th $6,000.
- Entry deadline: 22 Feb 2027. Final submission: 1 Mar 2027.
- Submission: Kaggle notebook, GPU RTX Pro 6000, offline, no internet.
- Public board: 16 games (including the 4 practice games); the
  private 16 decide the payout. Leader at verification time: 0.588.
- No purchase required; open worldwide except sanctioned regions.

## Roadmap

- [ ] Join the competition and wire the 4 practice games into `env.py`
  (replace the mocks with the real game loader).
- [ ] Learn key-to-visual-effect mappings (which key lights which
  panel / moves which sprite) for reaction and puzzle genres.
- [ ] Add an optional small open-weight vision-language policy for
  the planning step, served locally inside the notebook.
- [ ] Per-game time budgeting across the full 32-game run.

## License

Apache License 2.0. Copyright 2026 Reinaldy Alaratte.
