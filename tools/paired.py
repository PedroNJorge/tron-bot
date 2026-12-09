"""Paired comparison of the bots in a competition .jsonl (all bots played the same games).

    python tools/paired.py results/all.jsonl                 # every pair, as a matrix
    python tools/paired.py results/all.jsonl --a voronoi_greedy --b chambers_edges_parity

For each game, a bot's value is the mean rank of its seats. The difference a-b is taken inside the
game, so layout luck cancels. Negative = a is better (lower rank). Reported: mean difference,
95% interval (1.96 * sd / sqrt(n)), share of games a beat b, and a sign-test p-value.
"""

import argparse
import json
import math
from collections import defaultdict
from itertools import combinations

import numpy as np


def load(path):
    games = {}
    for line in open(path):
        if line.strip():
            g = json.loads(line)
            games[g["seed"]] = g  # a repeated seed is counted once
    per = defaultdict(dict)       # bot -> seed -> mean rank of its seats
    for seed, g in games.items():
        by = defaultdict(list)
        for seat, name in enumerate(g["seats"]):
            by[name].append(g["rank"][seat])
        for name, ranks in by.items():
            per[name][seed] = float(np.mean(ranks))
    return per, len(games)


def compare(per, a, b):
    seeds = sorted(set(per[a]) & set(per[b]))
    d = np.array([per[a][s] - per[b][s] for s in seeds])
    n = len(d)
    mean, error = d.mean(), 1.96 * d.std(ddof=1) / math.sqrt(n)
    wins, losses = int((d < 0).sum()), int((d > 0).sum())
    m = wins + losses  # two-sided sign test, normal approximation
    z = (wins - m / 2) / math.sqrt(m / 4) if m else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    return n, mean, error, wins / max(m, 1), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--a")
    ap.add_argument("--b")
    args = ap.parse_args()
    per, total = load(args.path)
    print(f"{total} distinct games")
    if args.a and args.b:
        n, mean, error, share, p = compare(per, args.a, args.b)
        print(f"{args.a} - {args.b}: {mean:+.2f} +- {error:.2f} over {n} games, "
              f"{args.a} better in {100 * share:.0f}% of decided games, sign-test p={p:.3f}")
        return
    names = sorted(per, key=lambda x: np.mean(list(per[x].values())))
    print(f"{'a - b (negative: a better)':<44}{'diff':>7}{'+-95%':>7}{'a wins':>8}{'p':>8}")
    for a, b in combinations(names, 2):
        n, mean, error, share, p = compare(per, a, b)
        flag = "  *" if abs(mean) > error else ""
        print(f"{a + ' - ' + b:<44}{mean:>+7.2f}{error:>7.2f}{100 * share:>7.0f}%{p:>8.3f}{flag}")
    print("* = the interval excludes zero")


if __name__ == "__main__":
    main()
