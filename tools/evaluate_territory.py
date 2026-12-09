"""Compare territory agents, full rooms and gate races against the same 16 bots."""

import argparse
import ctypes as ct
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from agents import (
    chambers_edges_parity, chambers_full_rooms, minimax_v2, space, territory,
    territory_articulation, territory_chambers,
)
from agents.bottleneck import with_bottleneck
from conversion import State
from tools.evaluation import RESULTS, evaluate_game, save_csv, start_rows, starts_for_seed
from tools.runner import _alive, _board_view, _parts, DIR_NAMES, lib, new_state, step

AGENTS = {
    "Space": space.play,
    "Voronoi Territory": territory.play,
    "Articulation": territory_articulation.play,
    "Chambers": territory_chambers.play,
    "Chamber Edges Parity": chambers_edges_parity.play,
    "Full Rooms": chambers_full_rooms.play,
}
AGENTS.update({
    f"{name} + Bottleneck": with_bottleneck(agent)
    for name, agent in list(AGENTS.items())
})


def play_layout(game, seed):
    starts = starts_for_seed(seed)
    seat = game % 17
    rows = []
    for name, agent in AGENTS.items():
        lineup = [chambers_edges_parity.play, territory_articulation.play] * 8
        lineup.insert(seat, agent)
        ranks, turns, timings = evaluate_game(lineup, starts)
        rows.append({
            "seed": seed, "seat": seat, "agent": name, "rank": float(ranks[seat]),
            "turns": turns, "decisions": len(timings[seat]),
            "max_move_ms": round(1000 * max(timings[seat]), 3),
            "over_1500_ms": sum(t > 1.5 for t in timings[seat]),
        })
    return rows, start_rows(seed, starts)


def minimax_agent(full_rooms, opponents, depth):
    if opponents == 0:
        return chambers_full_rooms.play if full_rooms else chambers_edges_parity.play
    return partial(minimax_v2.play, depth=depth, n_opponents=opponents, full_rooms=full_rooms)


def timing_positions(game_seed):
    """Keep opening, first close contact and first isolation from a local game."""
    game, seed = game_seed
    seat = game % 17
    state = new_state(starts_for_seed(seed))
    lineup = [chambers_edges_parity.play, territory_articulation.play] * 8
    lineup.insert(seat, chambers_edges_parity.play)
    positions, seen = [], set()
    lib.bfs_distances.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
    lib.bfs_distances.restype = ct.c_int
    for turn in range(2000):
        alive = _alive(state)
        if seat not in alive:
            break
        y, x, _ = _parts(state.players[seat])
        phases = ["opening"] if turn == 0 else []
        others = [_parts(state.players[p]) for p in alive if p != seat]
        distance = min((
            min(abs(y - oy), 128 - abs(y - oy)) + min(abs(x - ox), 128 - abs(x - ox))
            for oy, ox, _ in others
        ), default=256)
        if distance <= 6 and "contact" not in seen:
            phases.append("contact")
        if "isolated" not in seen:
            distances = np.empty((128, 128), np.intc)
            lib.bfs_distances(ct.byref(state.board), y, x, distances.ctypes.data)
            dy, dx = (1, 0, -1, 0), (0, -1, 0, 1)
            shared = any(
                not state.board[(oy + dy[d]) % 128][(ox + dx[d]) % 128]
                and distances[(oy + dy[d]) % 128, (ox + dx[d]) % 128] >= 0
                for oy, ox, heading in others
                for d in (heading, (heading - 1) % 4, (heading + 1) % 4)
            )
            if not shared:
                phases.append("isolated")
        for phase in phases:
            positions.append((seed, seat, turn, phase, bytes(state)))
            seen.add(phase)
        if len(seen) == 3 or len(alive) <= 1:
            break
        step(state, lineup)
    return positions


def position_inputs(state, seat):
    heads = {p: _parts(state.players[p]) for p in _alive(state)}
    y, x, direction = heads[seat]
    others = [(oy, ox, DIR_NAMES[d]) for p, (oy, ox, d) in heads.items() if p != seat]
    return _board_view(state).astype(np.int64), (y, x, DIR_NAMES[direction]), others


class MoveTooSlow(Exception):
    pass


def play_minimax_layout(case):
    game, seed, name, full_rooms, opponents, depth = case
    calls = []
    agent = minimax_agent(full_rooms, opponents, depth)

    def recorded(board, position, opponent_heads):
        start = perf_counter()
        move = agent(board, position, opponent_heads)
        spent = 1000 * (perf_counter() - start)
        calls.append(spent)
        if spent > 1500:
            raise MoveTooSlow
        return move

    seat = game % 17
    lineup = [chambers_edges_parity.play, territory_articulation.play] * 8
    lineup.insert(seat, recorded)
    try:
        ranks, turns, _ = evaluate_game(lineup, starts_for_seed(seed))
        rank, status = float(ranks[seat]), "complete"
    except MoveTooSlow:
        rank, turns, status = None, len(calls), "too_slow"
    row = {
        "seed": seed, "seat": seat, "agent": name, "rank": rank, "turns": turns,
        "avg_move_ms": float(np.mean(calls)), "max_move_ms": max(calls), "status": status,
    }
    moves = [
        {"agent": name, "seed": seed, "seat": seat, "turn": t, "kind": "game", "ms": ms}
        for t, ms in enumerate(calls, 1)
    ]
    return row, moves


def evaluate_minimax(args):
    """Screen runtime first, then play matched games for configurations that pass."""
    output = args.output
    prefix = output.with_suffix("")
    ranks, moves, summary = [], [], []
    layouts = [
        row for seed in range(args.seed, args.seed + args.games)
        for row in start_rows(seed, starts_for_seed(seed))
    ]
    save_csv(prefix.with_name(prefix.name + "_starts.csv"), layouts)
    with ProcessPoolExecutor(max_workers=4) as pool:
        batches = pool.map(timing_positions, enumerate(range(args.seed, args.seed + min(8, args.games))))
        positions = [position for batch in batches for position in batch]
        states = [State.from_buffer_copy(p[4]) for p in positions]
        np.savez_compressed(
            prefix.with_name(prefix.name + "_positions.npz"),
            boards=np.array([np.ctypeslib.as_array(s.board) for s in states]),
            players=np.array([list(s.players) for s in states], np.uint32),
            alive=np.array([s.playern for s in states], np.uint32),
            seeds=np.array([p[0] for p in positions]),
            seats=np.array([p[1] for p in positions]),
            turns=np.array([p[2] for p in positions]),
            phases=np.array([p[3] for p in positions]),
        )
        print(f"Timing screen: {len(positions)} saved positions.", flush=True)
        for full_rooms, label in ((False, "CEP"), (True, "Full Rooms")):
            two_opponents_passed = False
            for opponents, depth in ((0, 0), (1, 3), (2, 2), (2, 3), (3, 1), (3, 2)):
                name = label if opponents == 0 else f"{label} {opponents} opp d{depth}"
                if (opponents, depth) == (2, 3) and not two_opponents_passed:
                    summary.append({
                        "agent": name, "games": 0, "mean_rank": None, "firsts": None,
                        "avg_move_ms": None, "max_move_ms": None, "status": "skipped",
                    })
                    print(f"{name}: skipped because two opponents at depth 2 failed.", flush=True)
                    continue
                agent = minimax_agent(full_rooms, opponents, depth)
                samples, games = [], []
                for (seed, seat, turn, phase, _), state in zip(positions, states):
                    inputs = position_inputs(state, seat)
                    start = perf_counter()
                    agent(*inputs)
                    ms = 1000 * (perf_counter() - start)
                    samples.append({
                        "agent": name, "seed": seed, "seat": seat, "turn": turn,
                        "kind": phase, "ms": ms,
                    })
                passed = max(s["ms"] for s in samples) <= 1500
                print(f"{name}: screen max {max(s['ms'] for s in samples):.2f} ms.", flush=True)
                if passed:
                    for first in range(0, args.games, 4):
                        cases = [
                            (i, args.seed + i, name, full_rooms, opponents, depth)
                            for i in range(first, min(first + 4, args.games))
                        ]
                        for row, calls in pool.map(play_minimax_layout, cases):
                            games.append(row)
                            samples.extend(calls)
                            print(f"{name}: seed {row['seed']}, rank {row['rank']}, "
                                  f"max {row['max_move_ms']:.2f} ms.", flush=True)
                        if any(row["status"] == "too_slow" for row in games):
                            passed = False
                            break
                complete = passed and len(games) == args.games
                summary.append({
                    "agent": name, "games": len(games),
                    "mean_rank": float(np.mean([r["rank"] for r in games])) if complete else None,
                    "firsts": sum(r["rank"] == 1 for r in games) if complete else None,
                    "avg_move_ms": float(np.mean([s["ms"] for s in samples])),
                    "max_move_ms": max(s["ms"] for s in samples),
                    "status": "complete" if complete else "too_slow",
                })
                if (opponents, depth) == (2, 2):
                    two_opponents_passed = complete
                ranks.extend(games)
                moves.extend(samples)
                save_csv(prefix.with_name(prefix.name + "_moves.csv"), moves)
                save_csv(prefix.with_name(prefix.name + "_summary.csv"), summary)
                if ranks:
                    save_csv(output, ranks)
                print(summary[-1], flush=True)
    save_csv(prefix.with_name(prefix.name + "_summary.csv"), summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=32, help="Matched layouts per agent")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minimax", action="store_true", help="Compare chamber minimax configurations")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")
    args.output = args.output or RESULTS / ("minimax.csv" if args.minimax else "territory_variants.csv")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.minimax:
        evaluate_minimax(args)
        return

    rows, layouts = [], []
    with ProcessPoolExecutor(max_workers=4) as pool:
        games = pool.map(play_layout, range(args.games), range(args.seed, args.seed + args.games))
        for game, (results, positions) in enumerate(games, start=1):
            rows.extend(results)
            layouts.extend(positions)
            save_csv(args.output, rows)
            save_csv(args.output.with_name(args.output.stem + "_starts.csv"), layouts)
            print(f"{game}/{args.games}: " + ", ".join(
                f'{row["agent"]} {row["rank"]:g}' for row in results
            ), flush=True)

    summary = [
        {"agent": name, "games": args.games,
         "mean_rank": round(float(np.mean([row["rank"] for row in rows if row["agent"] == name])), 6),
         "firsts": sum(row["rank"] == 1 for row in rows if row["agent"] == name),
         "max_move_ms": max(row["max_move_ms"] for row in rows if row["agent"] == name),
         "over_1500_ms": sum(row["over_1500_ms"] for row in rows if row["agent"] == name)}
        for name in AGENTS
    ]
    save_csv(args.output.with_name(args.output.stem + "_summary.csv"), summary)
    for row in summary:
        print(f'{row["agent"]}: {row["mean_rank"]:.2f}')


if __name__ == "__main__":
    main()
