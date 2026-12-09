"""Seeded benchmark: candidate agent(s) against copies of a baseline agent.

Mirrors the official setup (project spec, sections 3 and 5):
  * 128x128 torus, N riders, no turn limit.
  * Starts on a regular lattice (each rider in its own row and column), shifted
    by a random offset, positions assigned to riders at random, random headings.
  * Score per game = final rank (1 = winner). Riders eliminated on the same turn
    share the average of the ranks they occupy. Lower is better.

Example (1 candidate vs 15 copies of the current submission, 20 seeded games):
    python tools/bench.py --cand minimax --base chambers_edges_parity \
        --games 20 --budget-ms 20

Control run (same seeds, candidate = baseline) tells you the expected rank of
an average rider: (N + 1) / 2 = 8.5 for N = 16.
"""
import argparse
import importlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from runner import play_game  # noqa: E402

N = 128
VALID = {"forward", "left", "right"}
TIME_LIMIT = 1.5  # seconds per move, as in the spec
DIRS = ("south", "west", "north", "east")


# --------------------------------------------------------------------------
# Start positions
# --------------------------------------------------------------------------
def _lattice_skew(n):
    """Skew k maximising the nearest-neighbour distance of the lattice."""
    best, best_k = -1.0, 1
    for k in range(1, max(n, 2)):
        if math.gcd(k, n) != 1:
            continue
        pts = [((i * N) // n, (((i * k) % n) * N) // n) for i in range(n)]
        d = min(
            math.hypot(min(abs(a - c), N - abs(a - c)), min(abs(b - e), N - abs(b - e)))
            for i, (a, b) in enumerate(pts)
            for (c, e) in pts[i + 1:]
        )
        if d > best:
            best, best_k = d, k
    return best_k


def spec_starts(n, rng):
    """Regular grid spread over the board, shifted, random assignment/heading."""
    k = _lattice_skew(n) if n > 1 else 1
    dr, dc = rng.randrange(N), rng.randrange(N)
    pts = [(((i * N) // n + dr) % N, ((((i * k) % n) * N) // n + dc) % N) for i in range(n)]
    rng.shuffle(pts)
    return [(r, c, rng.randrange(4)) for r, c in pts]


# --------------------------------------------------------------------------
# Safe agent wrapper: records the incidents the official engine records
# --------------------------------------------------------------------------
class Guard:
    def __init__(self, fn):
        self.fn = fn
        self.exceptions = 0
        self.illegal = 0
        self.timeouts = 0
        self.calls = 0
        self.times = []

    def __call__(self, board, position, opponent_heads):
        self.calls += 1
        t0 = time.perf_counter()
        try:
            move = self.fn(board, position, opponent_heads)
        except Exception:
            self.exceptions += 1
            move = "forward"
        dt = time.perf_counter() - t0
        self.times.append(dt)
        if dt > TIME_LIMIT:
            self.timeouts += 1
            move = "forward"
        if move not in VALID:
            self.illegal += 1
            move = "forward"
        return move


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------
def ranks_from_deaths(n, death_turn):
    """death_turn[i] = turn index when rider i died, or None if it survived.

    Survivors (at most one in practice) share the top ranks. Later death ranks
    higher; ties share the average of the ranks they occupy.
    """
    key = [math.inf if t is None else t for t in death_turn]
    order = sorted(range(n), key=lambda i: -key[i])
    ranks = [0.0] * n
    pos = 0
    while pos < n:
        end = pos
        while end + 1 < n and key[order[end + 1]] == key[order[pos]]:
            end += 1
        avg = (pos + end) / 2 + 1
        for j in range(pos, end + 1):
            ranks[order[j]] = avg
        pos = end + 1
    return ranks


def play_one(agents, starts, max_turns):
    n = len(agents)
    death = [None] * n
    # runner.play_game indexes riders by start order; player i == starts[i]
    def on_turn(turn, state, dead):
        for i in dead:
            death[i] = turn
    alive, turns, _ = play_game(agents, starts=starts, max_turns=max_turns, on_turn=on_turn)
    return ranks_from_deaths(n, death), turns, death


def load(name):
    return importlib.import_module("agents." + name).play


def summarize(label, values):
    if not values:
        return f"{label}: n/a"
    m = statistics.mean(values)
    se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else float("nan")
    return f"{label}: {m:.2f} ± {1.96 * se:.2f}"


def run_game(job):
    """One seeded game; returns plain data so it can cross a process boundary."""
    seed, n, ncand, cand_fn, base_fn, max_turns = job
    rng = random.Random(seed)
    random.seed(seed)  # agents that use the global RNG stay reproducible
    starts = spec_starts(n, rng)
    guards = [Guard(cand_fn if i < ncand else base_fn) for i in range(n)]
    t0 = time.perf_counter()
    ranks, turns, death = play_one(guards, starts, max_turns)
    dt = time.perf_counter() - t0
    stats = [(g.exceptions, g.illegal, g.timeouts, g.times if i < ncand else [max(g.times)] if g.times else [])
             for i, g in enumerate(guards)]
    return {"seed": seed, "ranks": ranks, "turns": turns, "death": death, "wall_s": dt, "stats": stats}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand", default="minimax", help="candidate module in agents/")
    ap.add_argument("--base", default="chambers_edges_parity", help="baseline module in agents/")
    ap.add_argument("--riders", type=int, default=16, help="total riders per game")
    ap.add_argument("--ncand", type=int, default=1, help="how many riders run the candidate")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0, help="first seed; game g uses seed0+g")
    ap.add_argument("--budget-ms", type=int, default=None,
                    help="search budget (sets TRON_BUDGET_MS before the candidate is imported)")
    ap.add_argument("--jobs", type=int, default=1, help="games played in parallel (one process each)")
    ap.add_argument("--max-turns", type=int, default=5000, help="safety cap only; the game has no turn limit")
    ap.add_argument("--json", default=None, help="write per-game results here")
    args = ap.parse_args()

    if args.budget_ms is not None:
        os.environ["TRON_BUDGET_MS"] = str(args.budget_ms)

    cand_fn, base_fn = load(args.cand), load(args.base)
    mod = sys.modules.get("agents." + args.cand)
    if mod is not None and hasattr(mod, "_lib") and mod._lib is None:
        print("WARNING: the candidate fell back to its pure-Python move (libtron.so did not load): results are meaningless",
              flush=True)
    n = args.riders
    rows = []
    cand_ranks, cand_surv, base_ranks, game_means = [], [], [], []
    exc = {"c": 0, "b": 0}
    ill = {"c": 0, "b": 0}
    tmo = {"c": 0, "b": 0}
    cand_times = []
    t_all = time.perf_counter()

    jobs = [(args.seed0 + g, n, args.ncand, cand_fn, base_fn, args.max_turns) for g in range(args.games)]
    if args.jobs > 1:
        import multiprocessing as mp
        pool_ = mp.get_context("fork").Pool(args.jobs)
        results = pool_.imap(run_game, jobs)  # in seed order
    else:
        results = map(run_game, jobs)

    for res in results:
        ranks, turns, death = res["ranks"], res["turns"], res["death"]
        c = [ranks[i] for i in range(args.ncand)]
        b = [ranks[i] for i in range(args.ncand, n)]
        cand_ranks += c
        base_ranks += b
        game_means.append(sum(c) / len(c))
        cand_surv += [turns if death[i] is None else death[i] for i in range(args.ncand)]
        for i, (e, il, tm, times) in enumerate(res["stats"]):
            k = "c" if i < args.ncand else "b"
            exc[k] += e
            ill[k] += il
            tmo[k] += tm
            if k == "c":
                cand_times += times
        rows.append({"seed": res["seed"], "turns": turns, "cand_rank": c, "ranks": ranks, "death": death, "wall_s": res["wall_s"]})
        print(f"seed {res['seed']:4d}  turns {turns:5d}  cand rank {', '.join(f'{x:.1f}' for x in c)}  ({res['wall_s']:.1f}s)", flush=True)
    if args.jobs > 1:
        pool_.close()

    def p99(t):
        t = sorted(t)
        return 1e3 * t[min(len(t) - 1, int(0.99 * len(t)))] if t else float("nan")

    print()
    print(f"candidate = {args.cand} x{args.ncand}   baseline = {args.base} x{n - args.ncand}   "
          f"games = {args.games}   seeds {args.seed0}..{args.seed0 + args.games - 1}")
    print(summarize("candidate avg rank (lower is better; random = %.1f)" % ((n + 1) / 2), cand_ranks))
    print(summarize("candidate per-game mean rank", game_means))
    print(summarize("baseline  avg rank", base_ranks))
    print(summarize("candidate survival (turns)", cand_surv))
    wins = sum(1 for r in cand_ranks if r == 1.0)
    print(f"candidate wins: {wins}/{len(cand_ranks)}")
    print(f"candidate move time: p99 {p99(cand_times):.1f} ms, max {1e3 * max(cand_times, default=float('nan')):.1f} ms")
    for tag, k in (("candidate", "c"), ("baseline", "b")):
        print(f"{tag} incidents: exceptions {exc[k]}, illegal {ill[k]}, timeouts {tmo[k]}")
    print(f"total wall time {time.perf_counter() - t_all:.1f}s")

    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()