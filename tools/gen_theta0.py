"""Teacher games for theta_0: chambers_edges_parity plays all 16 seats.

    python tools/gen_theta0.py --games 400 --workers 4

One file per game in datasets/theta0/teacher/. Existing games are skipped, so the
command can be stopped and restarted.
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
from learning.features import alive, encode, final_values, free_moves, lib, set_move, to_state, view  # noqa: E402

RIDERS = 16


class Recorder:
    def __init__(self):
        self.bits, self.heads, self.features, self.moves, self.player = [], [], [], [], []

    def add(self, state_of_player, move, player):
        bits, heads, features = encode(state_of_player)
        self.bits.append(bits)
        self.heads.append(heads)
        self.features.append(features)
        self.moves.append(move)
        self.player.append(player)

    def save(self, path, values):
        path = Path(path)
        temporary = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(
            temporary, bits=np.array(self.bits, np.uint8), heads=np.array(self.heads, np.int16),
            features=np.array(self.features, np.float32), moves=np.array(self.moves, np.int8),
            values=values[np.array(self.player, int)].astype(np.float32))
        temporary.replace(path)
        return len(self.moves)


def play_game(seed, path, keep, noise, max_turns):
    rng = random.Random(seed)
    random.seed(seed)
    starts = grid_starts()
    state = to_state(np.zeros((128, 128), np.uint8), starts[0], starts[1:])
    record = Recorder()
    death = np.zeros(RIDERS, int)
    turn = 0
    while len(living := alive(state)) > 1 and turn < max_turns:
        chosen = {}
        for player in living:  # everyone decides on the same board
            own = view(state, player)
            move = lib.choose_chambers_edges_parity_move(ct.byref(own))
            if rng.random() < keep:
                record.add(own, move, player)  # the label is always the teacher's move
            if rng.random() < noise:  # sometimes act differently, to visit new positions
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
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--keep", type=float, default=0.1, help="fraction of decisions saved")
    parser.add_argument("--noise", type=float, default=0.01, help="chance of a random free move")
    parser.add_argument("--max-turns", type=int, default=4000)
    parser.add_argument("--output", default=str(ROOT / "datasets" / "theta0" / "teacher"))
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, out / f"game_{s:06d}.npz") for s in range(args.first_seed, args.first_seed + args.games)]
    jobs = [(s, p) for s, p in jobs if not p.exists()]
    start, total = time.time(), 0
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(play_game, s, p, args.keep, args.noise, args.max_turns) for s, p in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            samples, turns = future.result()
            total += samples
            print(f"{done}/{len(jobs)} games, {total} samples, last game {turns} turns, "
                  f"{(time.time() - start) / done:.0f} s/game", flush=True)


if __name__ == "__main__":
    main()
