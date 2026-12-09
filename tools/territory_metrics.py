"""Territory statistics from the maps stored by voronoi_maps.py.

    python tools/territory_metrics.py maps --since 2026-11-24
    python tools/territory_metrics.py maps --team por-definir-ia --split 2026-12-01
    python tools/territory_metrics.py maps --csv territory.csv

Two tables, by team:
  share     the territory at turns 25, 50, 100, 200, 300, 500 as a multiple of a fair share
            (cells owned / cells owned by anyone, times the riders alive; 1.0 is fair), mean over
            the games in which the rider is alive at that turn.
  transfer  net cells gained from (+) or lost to (-) other living riders per --gap turns, in the
            phases 0-100, 100-200 and 200-300 (cells that became trail, or belonged to a rider that
            died, are not counted). The sum over all riders is about zero.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

CHECKPOINTS = (25, 50, 100, 200, 300, 500)
PHASES = ((0, 100), (100, 200), (200, 300))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--since")
    parser.add_argument("--min-players", type=int, default=14)
    parser.add_argument("--gap", type=int, default=20)
    parser.add_argument("--team", help="focus team, used with --split")
    parser.add_argument("--split", nargs="*", default=[], help="dates that start a new segment (focus team only)")
    parser.add_argument("--csv")
    args = parser.parse_args()

    share = defaultdict(lambda: defaultdict(list))      # (segment, team) -> checkpoint -> values
    gain = defaultdict(lambda: defaultdict(float))      # (segment, team) -> phase -> cells
    count = defaultdict(lambda: defaultdict(int))
    bounds = sorted(args.split)
    games = 0
    for path in sorted(Path(args.folder).glob("*.npz")):
        data = np.load(path)
        date, players = str(data["date"]), int(data["players"])
        if args.since and date < args.since or players < args.min_players:
            continue
        games += 1
        segment = next((f"from {b}" for b in reversed(bounds) if date >= b), f"before {bounds[0]}" if bounds else "all")
        names, turns, maps, alive = list(data["names"]), data["turns"], data["maps"], data["alive"]
        index = {int(t): k for k, t in enumerate(turns)}
        for turn in CHECKPOINTS:
            k = index.get(turn)
            if k is None:
                continue
            owned = np.bincount(maps[k][maps[k] < 250].ravel(), minlength=players)[:players]
            total, living = owned.sum(), alive[k].sum()
            for rider in np.nonzero(alive[k])[0]:
                share[(segment, names[rider])][turn].append(owned[rider] / total * living)
        for lo, hi in PHASES:
            for turn in range(lo, hi, args.gap):
                a, b = index.get(turn), index.get(turn + args.gap)
                if a is None or b is None:
                    continue
                before, after = maps[a].astype(np.int32), maps[b].astype(np.int32)
                moved = (before < 250) & (after < 250) & (before != after) & alive[b][np.minimum(before, players - 1)]
                pair = np.bincount(before[moved] * 16 + after[moved], minlength=256).reshape(16, 16)
                for rider in np.nonzero(alive[b])[0]:
                    key = (segment, names[rider])
                    gain[key][(lo, hi)] += pair[:, rider].sum() - pair[rider, :].sum()
                    count[key][(lo, hi)] += 1
    print(f"{games} games")
    keys = sorted({k for k in share}, key=lambda k: -np.mean(share[k][200] or [0]))
    if args.team:
        keys = [k for k in keys if k[1] == args.team]
    print("\nshare of territory (1.0 = fair), mean over riders alive at that turn")
    print(f"{'segment':<18}{'team':<28}" + "".join(f"{c:>7}" for c in CHECKPOINTS) + f"{'n@100':>7}")
    rows = []
    for key in keys:
        values = [np.mean(share[key][c]) if share[key][c] else float("nan") for c in CHECKPOINTS]
        rows.append([key[0], key[1], *values])
        print(f"{key[0]:<18}{key[1]:<28}" + "".join(f"{v:>7.2f}" for v in values) + f"{len(share[key][100]):>7}")
    print(f"\nnet cells per {args.gap}-turn interval (+ gained from others, - lost to others)")
    print(f"{'segment':<18}{'team':<28}" + "".join(f"{lo}-{hi}".rjust(10) for lo, hi in PHASES))
    for key in keys:
        values = [gain[key][p] / count[key][p] if count[key][p] else float("nan") for p in PHASES]
        print(f"{key[0]:<18}{key[1]:<28}" + "".join(f"{v:>+10.1f}" for v in values))
    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["segment", "team", *[f"share@{c}" for c in CHECKPOINTS]])
            writer.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
