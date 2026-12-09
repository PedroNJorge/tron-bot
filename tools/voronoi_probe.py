"""How fast is the C Voronoi, and how many neighbours does a rider have? (real positions)

    python tools/voronoi_probe.py transcripts_1205 --since 2026-11-24 --games 20

Needs `make` first (engine/voronoi.c is part of libtron.so). The transcripts are replayed with the
simulator; every --every turns, a few living riders are looked at in turn from their own point of view.
For each position it prints/accumulates:
  * N, the number of riders whose Voronoi region touches ours (directly or through a tie line),
  * the time of one Voronoi map in C (microseconds, averaged over 200 calls),
and then, by N, what the one-step look-ahead variants would cost in maps and milliseconds:
  own moves only     3 maps
  independent        3 + 9N maps   (each neighbour's 3 replies alone, the others keep going)
  joint              3 * 3^N maps  (all neighbours move at once)
and in what share of the positions each fits in a time budget. The first positions are also
compared with the numpy version (agents/voronoi_bot.py) to check that both give the same map.
"""

import argparse
import ctypes as ct
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from analyze_transcripts import parse_game  # noqa: E402
from gen_from_transcripts import parse  # noqa: E402
from learning.features import alive, lib, set_move, to_state, view  # noqa: E402

MAX_P = 20
lib.voronoi_map.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]
lib.voronoi_map.restype = ct.c_int
lib.voronoi_time_us.argtypes = [ct.c_void_p, ct.c_int]
lib.voronoi_time_us.restype = ct.c_double


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--since", default="2026-11-24")
    parser.add_argument("--games", type=int, default=20, help="how many games to replay")
    parser.add_argument("--every", type=int, default=25, help="look at one turn in this many")
    parser.add_argument("--riders", type=int, default=3, help="riders looked at per sampled turn")
    parser.add_argument("--budgets-ms", type=float, nargs="+", default=[5, 20, 100])
    parser.add_argument("--check", type=int, default=20, help="positions compared with the numpy version")
    args = parser.parse_args()

    from agents.voronoi_bot import voronoi as numpy_voronoi  # noqa: E402

    files = []
    for path in sorted(Path(args.folder).rglob("*.txt")):
        game = parse_game(path)
        if game and game[0]["players"] >= 14 and game[0]["date"] >= args.since and parse(path):
            files.append(path)
    files = files[:: max(1, len(files) // args.games)][: args.games]
    rng = np.random.default_rng(0)
    rows, checked, bad = [], 0, 0
    for path in files:
        names, starts, turns = parse(path)
        state = to_state(np.zeros((128, 128), np.uint8), starts[0], starts[1:])
        for turn in sorted(turns):
            living = alive(state)
            if {names[i] for i in living} != set(turns[turn]):
                break
            if turn % args.every == 0:
                for i in rng.choice(living, size=min(args.riders, len(living)), replace=False):
                    mine = view(state, int(i))
                    owner = np.empty(128 * 128, np.uint8)
                    near = (ct.c_uint32 * MAX_P)()
                    lib.voronoi_map(ct.byref(mine), owner.ctypes.data, near)
                    n = bin(near[0]).count("1")
                    microseconds = lib.voronoi_time_us(ct.byref(mine), 200)
                    rows.append((turn, n, microseconds, int((owner == 0).sum())))
                    if checked < args.check:
                        board = np.ctypeslib.as_array(mine.board) != 0
                        ids = alive(mine)
                        heads = [(mine.players[p] & 127, mine.players[p] >> 8 & 127) for p in ids]
                        reference = numpy_voronoi(board, heads)   # numbered 0..k-1 in the order of ids
                        reference = np.where(reference < 250, np.array(ids)[np.minimum(reference, len(ids) - 1)], reference)
                        checked += 1
                        bad += int((reference != owner.reshape(128, 128)).sum() > 0)
            for i in living:
                set_move(state, i, turns[turn][names[i]])
            lib.state_advance(ct.byref(state))
    print(f"{len(files)} games, {len(rows)} positions; C map vs numpy map: {checked - bad}/{checked} identical")
    times = [r[2] for r in rows]
    print(f"Voronoi map in C: mean {st.mean(times):.0f} us, median {st.median(times):.0f}, "
          f"p95 {sorted(times)[int(0.95 * len(times))]:.0f}, max {max(times):.0f}")
    ns = [r[1] for r in rows]
    print(f"neighbours N: mean {st.mean(ns):.2f}  std {st.pstdev(ns):.2f}  max {max(ns)}  median {st.median(ns)}")

    by = defaultdict(list)
    for turn, n, microseconds, area in rows:
        by[n].append(microseconds)
    print("\n  N  positions   us/map   own(3)   independent(3+9N)   joint(3*3^N)   [maps -> ms]")
    for n in sorted(by):
        us = st.mean(by[n])
        maps = (3, 3 + 9 * n, 3 * 3**n)
        print(f"{n:>3}{len(by[n]):>10}{us:>9.0f}" + "".join(f"   {m:>8} -> {m * us / 1000:>8.2f}" for m in maps))
    print("\nshare of positions where the variant fits in the time budget:")
    print("budget ms   independent   joint")
    for budget in args.budgets_ms:
        ind = np.mean([(3 + 9 * n) * us / 1000 <= budget for _, n, us, _ in rows])
        joint = np.mean([3 * 3**n * us / 1000 <= budget for _, n, us, _ in rows])
        print(f"{budget:>9.0f}{100 * ind:>11.1f}%{100 * joint:>8.1f}%")
    worst = max(n for n in by if 3 * 3**n * st.mean(by[n]) / 1000 <= args.budgets_ms[-1])
    print(f"\nlargest N for which the joint variant fits in {args.budgets_ms[-1]:.0f} ms: {worst}")


if __name__ == "__main__":
    main()
