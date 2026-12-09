"""Games for theta_0 labelled by the teacher, chambers_edges_parity.

Teacher games: the teacher plays all 16 seats.

    python tools/gen_theta0.py --games 400 --workers 4

DAgger: a trained network plays some seats, the teacher the others, and every
saved position is labelled with the move the teacher would make there. Only
positions reached by the network's seats are saved, unless --record-all is given.

    python tools/gen_theta0.py --net checkpoints/theta0/best.pt --net-seats 8 \\
        --games 300 --first-seed 100000 --output datasets/theta0/dagger1

One file per game, named by its seed. Existing games are skipped, so the command
can be stopped and restarted. Use a new --first-seed or folder for new data.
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
_net = None


def net_move(own, path):
    """Most probable free move of the network for player 0 of `own`."""
    global _net
    import torch
    from learning.model import TronNet, make_board

    if _net is None:
        torch.set_num_threads(1)
        _net = TronNet()
        _net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        _net.eval()
    bits, heads, features = encode(own)
    with torch.inference_mode():
        logits, _ = _net(make_board(torch.from_numpy(bits)[None], torch.from_numpy(heads)[None]),
                         torch.from_numpy(features)[None])
    free = torch.from_numpy(features[[0, 4, 8]] > 0.5)[None]
    if free.any():
        logits = logits.masked_fill(~free, -1e9)
    return int(logits.argmax())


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


def play_game(seed, path, keep, noise, max_turns, net=None, net_seats=0, record_all=False):
    rng = random.Random(seed)
    random.seed(seed)
    starts = grid_starts()
    state = to_state(np.zeros((128, 128), np.uint8), starts[0], starts[1:])
    record = Recorder()
    # Seats driven by the network (none for a teacher-only game).
    network = set(random.Random(~seed).sample(range(RIDERS), net_seats)) if net else set()
    death = np.zeros(RIDERS, int)
    turn = 0
    while len(living := alive(state)) > 1 and turn < max_turns:
        chosen = {}
        for player in living:  # everyone decides on the same board
            own = view(state, player)
            move = lib.choose_chambers_edges_parity_move(ct.byref(own))  # the label
            if rng.random() < keep and (record_all or not network or player in network):
                record.add(own, move, player)
            if player in network:
                move = net_move(own, net)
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
    parser.add_argument("--net", help="checkpoint that plays some seats (DAgger)")
    parser.add_argument("--net-seats", type=int, default=8, help="seats played by the network")
    parser.add_argument("--record-all", action="store_true",
                        help="with --net, also save the teacher seats' positions")
    parser.add_argument("--output", default=str(ROOT / "datasets" / "theta0" / "teacher"))
    args = parser.parse_args()
    if args.net and not 1 <= args.net_seats <= RIDERS:
        parser.error("--net-seats must be between 1 and 16")
    if args.net and Path(args.output) == ROOT / "datasets" / "theta0" / "teacher":
        parser.error("give --output a new folder for DAgger data, not the teacher folder")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, out / f"game_{s:06d}.npz") for s in range(args.first_seed, args.first_seed + args.games)]
    jobs = [(s, p) for s, p in jobs if not p.exists()]
    start, total = time.time(), 0
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(play_game, s, p, args.keep, args.noise, args.max_turns, args.net,
                                args.net_seats, args.record_all) for s, p in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            samples, turns = future.result()
            total += samples
            print(f"{done}/{len(jobs)} games, {total} samples, last game {turns} turns, "
                  f"{(time.time() - start) / done:.0f} s/game", flush=True)


if __name__ == "__main__":
    main()
