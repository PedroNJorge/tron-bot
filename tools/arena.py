"""Paired, seeded comparison of one rider against a field of opponents.

Every seed is played twice from the same shifted-grid start: once with the
candidate in seat 0 and once with the baseline there. A game stops as soon as
seat 0 dies, because its rank is then fixed.

    python tools/arena.py --candidate mcts --baseline chambers_edges_parity \
        --opponents chambers_edges_parity --seeds 20 --time-ms 100
"""

import argparse
import importlib
import json
import os
import random
import sys
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from runner import new_state, step, _alive  # noqa: E402

RIDERS = 16


def grid_starts():
    """4x4 grid, each rider in its own row and column, shifted and shuffled."""
    dy, dx = random.randrange(128), random.randrange(128)
    starts = [((dy + 32 * r + 8 * c) % 128, (dx + 32 * c + 8 * r) % 128, random.randrange(4))
              for r in range(4) for c in range(4)]
    random.shuffle(starts)
    return starts


def play_one(job):
    seed, focus, field, time_ms = job
    os.environ["MCTS_TIME_MS"] = str(time_ms)
    names = [focus] + [field[i % len(field)] for i in range(RIDERS - 1)]
    agents = [importlib.import_module(f"agents.{name}").play for name in names]
    random.seed(seed)
    state = new_state(grid_starts())
    timings, turn, dying_with = {}, 0, 0
    alive = _alive(state)
    while len(alive) > 1 and 0 in alive:
        dead = step(state, agents + [agents[-1]] * 4, timings=timings)
        turn += 1
        alive = _alive(state)
        if 0 in dead:
            dying_with = len(dead) - 1
    others = len([i for i in alive if i != 0])
    rank = 1.0 if 0 in alive else 1 + others + dying_with / 2
    moves = timings.get(0, [0])
    return dict(seed=seed, agent=focus, rank=rank, survived=turn,
                mean_ms=1000 * float(np.mean(moves)), max_ms=1000 * max(moves))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", default="mcts")
    parser.add_argument("--baseline", default="chambers_edges_parity")
    parser.add_argument("--opponents", nargs="+", default=["chambers_edges_parity"])
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--time-ms", type=int, default=100)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--seconds", type=float, default=0, help="stop starting new seeds after this")
    parser.add_argument("--output", help="append one JSON line per game")
    args = parser.parse_args()

    results, start = [], time.time()
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    bar = tqdm(total=2 * len(seeds), unit="game")
    with ProcessPoolExecutor(args.workers) as pool:
        while seeds and not (args.seconds and time.time() - start > args.seconds):
            batch, seeds = seeds[:args.workers], seeds[args.workers:]
            jobs = [(s, a, args.opponents, args.time_ms)
                    for s in batch for a in (args.candidate, args.baseline)]
            for result in pool.map(play_one, jobs):
                results.append(result)
                bar.update(1)
                if args.output:
                    with open(args.output, "a") as f:
                        f.write(json.dumps(result) + "\n")
    bar.close()
    summarise(results, args.candidate, args.baseline)


def summarise(results, candidate, baseline):
    half = len(results) // 2
    if not half:
        return
    a = sorted((r for i, r in enumerate(results) if i % 2 == 0), key=lambda r: r["seed"])
    b = sorted((r for i, r in enumerate(results) if i % 2 == 1), key=lambda r: r["seed"])
    diff = np.array([x["rank"] - y["rank"] for x, y in zip(a, b)])
    error = 1.96 * diff.std(ddof=1) / len(diff) ** 0.5 if len(diff) > 1 else float("nan")
    for name, group in ((candidate, a), (baseline, b)):
        print(f"{name:24s} rank {np.mean([r['rank'] for r in group]):.2f}  "
              f"survived {np.mean([r['survived'] for r in group]):.0f}  "
              f"ms mean {np.mean([r['mean_ms'] for r in group]):.1f} "
              f"max {max(r['max_ms'] for r in group):.1f}")
    print(f"pairs {len(diff)}  rank difference {diff.mean():+.2f} +- {error:.2f} (95%, negative = candidate better)")


if __name__ == "__main__":
    main()
