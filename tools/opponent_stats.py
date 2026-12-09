"""How close are opponents during real games? Evidence for choosing k and the horizon.

Plays seeded games between copies of one agent and, every few turns, asks the C
opponent selection (agents/minimax/opponents.h) what every living rider sees:
the path distance to its 1st, 2nd and 3rd nearest reachable opponent, and how
many opponents it can reach at all.

    python tools/opponent_stats.py --agent chambers_edges_parity --games 2
"""
import argparse
import ctypes as ct
import importlib
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from conversion import State  # noqa: E402
from runner import play_game  # noqa: E402
from bench import spec_starts  # noqa: E402

MAX_P = 20
lib = ct.CDLL(str(ROOT / "libtron.so"))
lib.minimax_select_opponents.argtypes = [
    ct.POINTER(State), ct.c_int, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)]
lib.minimax_select_opponents.restype = ct.c_int


def view_from(state, rider):
    """Copy of the state in which `rider` is player 0 (the agent the C code looks from)."""
    copy = State()
    ct.memmove(ct.byref(copy), ct.byref(state), ct.sizeof(State))
    a, b = copy.players[0], copy.players[rider]
    copy.players[0], copy.players[rider] = b, a
    bit0, bitr = copy.playern & 1, (copy.playern >> rider) & 1
    copy.playern = (copy.playern & ~(1 | (1 << rider))) | bitr | (bit0 << rider)
    return copy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="chambers_edges_parity")
    ap.add_argument("--riders", type=int, default=16)
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--every", type=int, default=10, help="sample every N turns")
    ap.add_argument("--seed0", type=int, default=0)
    args = ap.parse_args()

    play = importlib.import_module("agents." + args.agent).play
    samples = []  # (turn, d1, d2, d3, connected, living)
    call_times = []

    for g in range(args.games):
        rng = random.Random(args.seed0 + g)
        random.seed(args.seed0 + g)
        starts = spec_starts(args.riders, rng)

        def on_turn(turn, state, dead):
            if turn % args.every:
                return
            for rider in range(MAX_P):
                if not (state.playern >> rider) & 1:
                    continue
                s = view_from(state, rider)
                players, dists, conn = (ct.c_int * MAX_P)(), (ct.c_int * MAX_P)(), ct.c_int()
                t0 = time.perf_counter()
                k = lib.minimax_select_opponents(ct.byref(s), 3, players, dists, ct.byref(conn))
                call_times.append(time.perf_counter() - t0)
                d = [dists[i] for i in range(k)] + [None] * (3 - k)
                living = bin(state.playern).count("1") - 1
                samples.append((turn, d[0], d[1], d[2], conn.value, living))

        play_game([play] * args.riders, starts=starts, max_turns=5000, on_turn=on_turn)

    print(f"{len(samples)} rider-samples from {args.games} games of {args.riders} x {args.agent}")
    print(f"selection cost: mean {1e3 * statistics.mean(call_times):.3f} ms, "
          f"max {1e3 * max(call_times):.3f} ms per call (includes ctypes overhead)\n")

    def row(label, rows):
        if not rows:
            return
        d1 = [r[1] for r in rows if r[1] is not None]
        isolated = sum(1 for r in rows if r[4] == 0)
        within = lambda x, i: 100 * sum(1 for r in rows if r[i] is not None and r[i] <= x) / len(rows)
        med = statistics.median(d1) if d1 else float("nan")
        print(f"{label:<14}{len(rows):>7}  isolated {100 * isolated / len(rows):5.1f}%  "
              f"median d1 {med:5.1f}  d1<=4 {within(4, 1):5.1f}%  d1<=10 {within(10, 1):5.1f}%  "
              f"d1<=20 {within(20, 1):5.1f}%  |  d2<=10 {within(10, 2):5.1f}%  d3<=10 {within(10, 3):5.1f}%  "
              f"d3<=20 {within(20, 3):5.1f}%")

    print("d1/d2/d3 = path distance to the 1st/2nd/3rd nearest reachable opponent; "
          "isolated = no opponent reachable.\n")
    for lo, hi in ((0, 100), (100, 300), (300, 700), (700, 10 ** 9)):
        row(f"turns {lo}-{hi if hi < 10 ** 9 else 'end'}", [s for s in samples if lo <= s[0] < hi])
    row("all turns", samples)


if __name__ == "__main__":
    main()
