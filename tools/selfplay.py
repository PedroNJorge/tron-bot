"""Games in which the network-guided MCTS plays some seats and records what it found.
The search and the network run in C (agents/mcts_cnet.py).

For every saved position the policy target is the share of root visits each move
got, and the value target is the rider's final result. The other seats are played
by fixed C agents, as in tools/arena.py.

    python tools/selfplay.py --net checkpoints/theta0/best_v1.pt --sims 200 \\
        --games 300 --first-seed 300000 --output datasets/theta1/selfplay1

One file per game, named by its seed; finished games are skipped on restart.
Train on them with learning/train.py (it reads the `policy` array).
"""

import argparse
import ctypes as ct
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from arena import grid_starts  # noqa: E402
from learning.features import State, alive, encode, final_values, free_moves, lib, set_move, to_state, view  # noqa: E402

RIDERS = 16
C_AGENTS = {"chambers_edges_parity": "choose_chambers_edges_parity_move",
            "territory_chambers": "choose_chamber_territory_move",
            "territory_articulation": "choose_articulated_territory_move",
            "territory": "choose_territory_move", "space": "choose_space_move"}


def c_agent(name):
    f = getattr(lib, C_AGENTS[name])
    f.argtypes = [ct.POINTER(State)]
    f.restype = ct.c_int
    return f


class Recorder:
    def __init__(self):
        self.rows = {k: [] for k in ("bits", "heads", "features", "policy", "root_q", "player")}

    def add(self, own, visits, q, player):
        bits, heads, features = encode(own)
        for k, v in zip(self.rows, (bits, heads, features, visits / visits.sum(), q, player)):
            self.rows[k].append(v)

    def save(self, path, values):
        r = self.rows
        path = Path(path)
        temporary = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(
            temporary, bits=np.array(r["bits"], np.uint8), heads=np.array(r["heads"], np.int16),
            features=np.array(r["features"], np.float32), policy=np.array(r["policy"], np.float32),
            root_q=np.array(r["root_q"], np.float32),
            values=values[np.array(r["player"], int)].astype(np.float32))
        temporary.replace(path)
        return len(r["player"])


def play_game(seed, path, net, sims, mcts_seats, keep, noise, opponents, max_turns, c_puct):
    os.environ["TRON_WEIGHTS"] = net
    os.environ["MCTS_CPUCT"] = str(c_puct)
    from agents import mcts_cnet  # search and network in C

    rng = random.Random(seed)
    random.seed(seed)
    starts = grid_starts()
    state = to_state(np.zeros((128, 128), np.uint8), starts[0], starts[1:])
    seats = random.Random(~seed).sample(range(RIDERS), mcts_seats)
    others = {s: c_agent(random.Random(seed * 31 + s).choice(opponents)) for s in range(RIDERS) if s not in seats}
    record, death, turn = Recorder(), np.zeros(RIDERS, int), 0
    while len(living := alive(state)) > 1 and turn < max_turns:
        chosen = {}
        for player in living:
            own = view(state, player)
            if player in seats:
                move = mcts_cnet.search(own, 10 ** 6, sims)
                visits = np.array(mcts_cnet.last["visits"], np.float32)
                if visits.sum() > 0 and rng.random() < keep:
                    record.add(own, visits, np.array(mcts_cnet.last["q"], np.float32), player)
            else:
                move = others[player](ct.byref(own))
            if rng.random() < noise:  # occasionally act differently, to visit new positions
                options = [m for m, ok in enumerate(free_moves(own)) if ok]
                if options:
                    move = rng.choice(options)
            chosen[player] = move
        for player, move in chosen.items():
            set_move(state, player, move)
        lib.state_advance(ct.byref(state))
        turn += 1
        for player in living:
            if not state.playern >> player & 1:
                death[player] = turn
    death[alive(state)] = turn + 1
    return record.save(path, final_values(death)), turn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", required=True, help="checkpoint (.pt) or weight file (.bin) that guides the search")
    parser.add_argument("--sims", type=int, default=200, help="simulations per move")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=300000)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--mcts-seats", type=int, default=2, help="seats played by the search")
    parser.add_argument("--keep", type=float, default=1.0, help="fraction of the search's decisions saved")
    parser.add_argument("--noise", type=float, default=0.01, help="chance of a random free move")
    parser.add_argument("--opponents", nargs="+", default=["chambers_edges_parity"], choices=sorted(C_AGENTS),
                        help="C agents for the other seats (each seat picks one at random)")
    parser.add_argument("--c-puct", type=float, default=2.0)
    parser.add_argument("--max-turns", type=int, default=4000)
    parser.add_argument("--output", default=str(ROOT / "datasets" / "theta1" / "selfplay1"))
    args = parser.parse_args()

    weights = Path(args.net).resolve()
    if weights.suffix == ".pt":  # the search runs on the exported weights
        from export_net import export  # noqa: E402

        weights = export(weights)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, out / f"game_{s:06d}.npz") for s in range(args.first_seed, args.first_seed + args.games)]
    jobs = [(s, p) for s, p in jobs if not p.exists()]
    start, total = time.time(), 0
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(play_game, s, p, str(weights), args.sims, args.mcts_seats,
                               args.keep, args.noise, args.opponents, args.max_turns, args.c_puct)
                   for s, p in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            samples, turns = future.result()
            total += samples
            print(f"{done}/{len(jobs)} games, {total} samples, last game {turns} turns, "
                  f"{(time.time() - start) / done:.0f} s/game", flush=True)


if __name__ == "__main__":
    main()
