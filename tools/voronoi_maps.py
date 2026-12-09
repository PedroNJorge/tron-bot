"""Replay tournament transcripts and store the Voronoi map of the board at every few turns.

    python tools/voronoi_maps.py transcripts --output maps --workers 4
    python tools/voronoi_maps.py transcripts --output maps --part 0 --parts 3   # machine 1 of 3

One .npz per game, named date_file.npz. Existing files are skipped, so a run can be repeated or
resumed, and --part i --parts N gives machine i every N-th game (games sorted by name), so several
machines can work on the same folder without overlapping. Copy all the outputs into one folder
afterwards.

Contents of a file (S snapshots, N riders, in the order of the transcript's START block, which is
also the player index of the simulator):
    maps    uint8 [S, 128, 128]  owner of each cell: the rider (0..N-1) that reaches it first;
                                 TIE = 250 (two riders reach it on the same step), FREE = 251 (free but
                                 nobody can reach it), WALL = 255 (trail or head)
    turns   int32 [S]            turn number of each snapshot (the board before that turn's moves)
    alive   bool  [S, N]         who is alive at the snapshot
    heads   int16 [S, N, 2]      row, column of every head (-1 when dead)
    names, rank (final rank of each rider), survived, plus date, seed, ms and players
"""

import argparse
import ctypes as ct
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from analyze_transcripts import parse_game  # noqa: E402
from gen_from_transcripts import parse  # noqa: E402
from learning.features import alive, lib, set_move, to_state  # noqa: E402

TIE, FREE, WALL = 250, 251, 255


def voronoi(board, heads, ids):
    """Owner map by simultaneous breadth-first search from all heads on the 128 x 128 torus."""
    owner = np.full((128, 128), FREE, np.uint8)
    owner[board != 0] = WALL
    for (row, column), rider in zip(heads, ids):
        owner[row, column] = rider
    front = owner < TIE
    while front.any():
        spread = np.where(front, owner, 0).astype(np.int16)
        spread[~front] = -1
        high = np.full((128, 128), -1, np.int16)
        low = np.full((128, 128), 999, np.int16)
        for axis in (0, 1):
            for shift in (-1, 1):
                moved = np.roll(spread, shift, axis)
                high = np.maximum(high, moved)
                low = np.minimum(low, np.where(moved >= 0, moved, 999))
        new = (owner == FREE) & (high >= 0)
        tie = new & (high != low)
        owner[new & ~tie] = high[new & ~tie]
        owner[tie] = TIE
        front = new & ~tie
    return owner


def convert(job):
    path, out, every, max_turn = job
    target = out / f"{path.parent.name}_{path.stem}.npz"
    if target.exists():
        return path.name, "skipped", 0.0
    start = time.time()
    parsed, game = parse(path), parse_game(path)
    if parsed is None or game is None:
        return path.name, "no moves in this transcript", 0.0
    names, starts, turns = parsed
    info, rows = game
    ranks = {r["team"]: (r["rank"], r["survived"]) for r in rows}
    n = len(names)
    state = to_state(np.zeros((128, 128), np.uint8), starts[0], starts[1:])
    last = max(turns)
    maps, when, living, heads_out = [], [], [], []
    for turn in sorted(turns):
        if turn > max_turn:
            break
        liv = alive(state)
        if {names[i] for i in liv} != set(turns[turn]):
            return path.name, f"replay disagrees with the transcript at turn {turn}", 0.0
        if turn % every == 0 or turn == min(turns) or turn == last:
            board = np.ctypeslib.as_array(state.board)
            heads = [(state.players[i] & 127, state.players[i] >> 8 & 127) for i in liv]
            maps.append(voronoi(board, heads, liv))
            when.append(turn)
            mask = np.zeros(n, bool)
            mask[liv] = True
            living.append(mask)
            h = np.full((n, 2), -1, np.int16)
            for i, (row, column) in zip(liv, heads):
                h[i] = row, column
            heads_out.append(h)
        for i in liv:
            set_move(state, i, turns[turn][names[i]])
        lib.state_advance(ct.byref(state))
    if not maps:
        return path.name, "nothing to store", 0.0
    np.savez_compressed(
        target, maps=np.stack(maps), turns=np.array(when, np.int32), alive=np.stack(living),
        heads=np.stack(heads_out), names=np.array(names), rank=np.array([ranks.get(x, (np.nan, -1))[0] for x in names], np.float32),
        survived=np.array([ranks.get(x, (np.nan, -1))[1] for x in names], np.int32), date=info["date"], seed=info["seed"],
        ms=info["ms"], players=n)
    return path.name, f"{len(maps)} snapshots", time.time() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--output", default="maps")
    parser.add_argument("--every", type=int, default=1, help="one snapshot every this many turns (1 = every turn, about 20 s and 0.6 MB per game)")
    parser.add_argument("--max-turn", type=int, default=10**9)
    parser.add_argument("--since", help="first date, YYYY-MM-DD (the 1500 ms era starts 2026-11-24)")
    parser.add_argument("--min-players", type=int, default=14)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for path in sorted(Path(args.folder).rglob("*.txt")):
        game = parse_game(path)
        if not game or game[0]["players"] < args.min_players:
            continue
        if args.since and game[0]["date"] < args.since:
            continue
        paths.append(path)
    mine = paths[args.part :: args.parts]
    print(f"{len(paths)} games match, {len(mine)} are for part {args.part}/{args.parts}", flush=True)
    jobs = [(path, out, args.every, args.max_turn) for path in mine]
    done = 0
    with Pool(args.workers) as pool:
        for name, status, seconds in pool.imap_unordered(convert, jobs):
            done += 1
            print(f"[{done}/{len(jobs)}] {name}: {status}" + (f" ({seconds:.0f}s)" if seconds else ""), flush=True)


if __name__ == "__main__":
    main()
