"""Full competition: all the listed bots play in the SAME games, like the real tournament.

    python tools/competition.py --roster voronoi_bot:1 mcts_cnet:1 territory_chambers:1 space:1 \
        territory:1 territory_articulation:1 chambers_edges_parity:10 --games 100000 --hours 7 \
        --workers 4 --time-ms 300 --output results/competition.jsonl

The roster gives a bot name (a module in agents/) and how many seats it gets; the counts must add up
to 16. Every game is seeded: the seed fixes the start positions (shifted 4 x 4 grid) and the seat
order (random permutation of the roster), so the seats rotate and a game can be replayed. A game
is played to the end (no early stop), every rider gets its rank (shared deaths share the average
rank) and its survival, one JSON line per game is appended to --output. Seeds already in --output
are skipped, so the run can be stopped and resumed, and several machines can use disjoint
--first-seed ranges (copy the .jsonl files together afterwards).

Ctrl-C or --hours stops cleanly after the games in flight. The summary is printed every
--report games and at the end; `python tools/competition.py --summary results/competition.jsonl`
prints it from a file without playing.
"""

import argparse
import importlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from arena import grid_starts  # noqa: E402
from runner import _alive, new_state, step  # noqa: E402

RIDERS = 16


def parse_roster(items):
    roster = []
    for item in items:
        name, _, count = item.partition(":")
        roster += [name] * int(count or 1)
    if len(roster) != RIDERS:
        raise SystemExit(f"the roster has {len(roster)} seats, it needs {RIDERS}")
    return roster


def play_game(job):
    seed, roster, time_ms, max_turns = job
    os.environ["MCTS_TIME_MS"] = str(time_ms)
    rng = random.Random(seed)
    seats = roster[:]
    rng.shuffle(seats)
    modules = {}
    agents = []
    for name in seats:
        if name not in modules:
            modules[name] = importlib.import_module(f"agents.{name}").play
        agents.append(modules[name])
    random.seed(seed)
    state = new_state(grid_starts())
    rank = [0.0] * RIDERS
    survived = [0] * RIDERS
    timings = {}
    alive = _alive(state)
    turn = 0
    while len(alive) > 1 and turn < max_turns:
        dead = step(state, agents, timings=timings)
        turn += 1
        alive = _alive(state)
        for i in dead:
            survived[i] = turn
            rank[i] = len(alive) + (len(dead) + 1) / 2
    for i in alive:                      # survivors share the top ranks
        survived[i] = turn
        rank[i] = (1 + len(alive)) / 2
    mean_ms = {i: 1000 * float(np.mean(t)) for i, t in timings.items()}
    max_ms = {i: 1000 * max(t) for i, t in timings.items()}
    return dict(seed=seed, turns=turn, seats=seats, rank=rank, survived=survived,
                mean_ms=[round(mean_ms.get(i, 0), 2) for i in range(RIDERS)],
                max_ms=[round(max_ms.get(i, 0), 1) for i in range(RIDERS)])


def summarise(path):
    games = [json.loads(line) for line in open(path) if line.strip()]
    if not games:
        print("no games yet")
        return
    per = defaultdict(list)          # bot -> per-game mean rank over its seats
    surv = defaultdict(list)
    slow = defaultdict(float)
    wins = defaultdict(float)
    for g in games:
        by = defaultdict(list)
        for seat, name in enumerate(g["seats"]):
            by[name].append(seat)
        for name, seats in by.items():
            per[name].append(np.mean([g["rank"][s] for s in seats]))
            surv[name].append(np.mean([g["survived"][s] for s in seats]))
            slow[name] = max(slow[name], max(g["max_ms"][s] for s in seats))
            wins[name] += sum(g["rank"][s] == 1.0 for s in seats) / len(seats)
    print(f"{len(games)} games, seeds {min(g['seed'] for g in games)}..{max(g['seed'] for g in games)}")
    print(f"{'bot':<26}{'seats':>6}{'games':>7}{'rank':>7}{'+-95%':>7}{'surv':>7}{'win%':>7}{'max ms':>8}")
    seats_of = {name: g["seats"].count(name) for g in games[:1] for name in set(g["seats"])}
    for name in sorted(per, key=lambda n: np.mean(per[n])):
        values = np.array(per[name])
        error = 1.96 * values.std(ddof=1) / len(values) ** 0.5 if len(values) > 1 else float("nan")
        print(f"{name:<26}{seats_of.get(name, 0):>6}{len(values):>7}{values.mean():>7.2f}{error:>7.2f}"
              f"{np.mean(surv[name]):>7.0f}{100 * wins[name] / len(values):>7.1f}{slow[name]:>8.0f}")
    print("rank 8.5 = average of 16 riders; +-95% is over games (seats of the same bot are averaged first)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--roster", nargs="+")
    parser.add_argument("--games", type=int, default=100000)
    parser.add_argument("--first-seed", type=int, default=700000)
    parser.add_argument("--time-ms", type=int, default=300, help="search time for mcts bots")
    parser.add_argument("--max-turns", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--hours", type=float, default=0, help="stop starting games after this long")
    parser.add_argument("--report", type=int, default=20)
    parser.add_argument("--output", default="results/competition.jsonl")
    parser.add_argument("--summary", help="only summarise this .jsonl")
    args = parser.parse_args()
    if args.summary:
        summarise(args.summary)
        return
    roster = parse_roster(args.roster)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["seed"] for line in open(out) if line.strip()}
    seeds = [s for s in range(args.first_seed, args.first_seed + args.games) if s not in done]
    print(f"{len(done)} games already in {out}; roster {sorted(set(roster))}", flush=True)
    start, finished = time.time(), 0
    with ProcessPoolExecutor(args.workers) as pool:
        pending = {}
        try:
            while seeds or pending:
                stop = args.hours and time.time() - start > args.hours * 3600
                while seeds and len(pending) < args.workers and not stop:
                    seed = seeds.pop(0)
                    pending[pool.submit(play_game, (seed, roster, args.time_ms, args.max_turns))] = seed
                if not pending:
                    break
                for future in [f for f in pending if f.done()]:
                    pending.pop(future)
                    with open(out, "a") as handle:
                        handle.write(json.dumps(future.result()) + "\n")
                    finished += 1
                    if finished % args.report == 0:
                        print(f"\n--- {finished} games this run, {(time.time() - start) / 3600:.1f} h", flush=True)
                        summarise(out)
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("stopping after the games in flight", flush=True)
            for future in pending:
                with open(out, "a") as handle:
                    handle.write(json.dumps(future.result()) + "\n")
    summarise(out)


if __name__ == "__main__":
    main()
