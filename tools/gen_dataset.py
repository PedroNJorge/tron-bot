"""Save complete teacher games as one compressed NumPy file per seed."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import random

import numpy as np

from runner import MAX_P, _alive, _board_view, _parts, default_starts, new_state, step
from agents.chambers_edges_parity import play as teacher

GAMES = 100
FIRST_SEED = 0
PLAYERS = 17
WORKERS = os.process_cpu_count() or 1
OUTPUT = Path(__file__).resolve().parent.parent / "datasets" / "chambers_edges_parity"
MOVES = ("forward", "left", "right")


def generate_game(seed, players=PLAYERS):
    if not 2 <= players <= MAX_P:
        raise ValueError("Use 2 to 20 players")

    random.seed(seed)
    state = new_state(default_starts(players))
    boards, heads = [], []
    board_indices, player_ids, moves = [], [], []
    death_turns = np.zeros(players, dtype=np.int32)

    def recording_agent(player):
        def play(board, position, opponent_heads):
            move = teacher(board, position, opponent_heads)
            board_indices.append(turn)
            player_ids.append(player)
            moves.append(MOVES.index(move))
            return move
        return play

    agents = [recording_agent(player) for player in range(players)]

    turn = 0
    while len(alive := _alive(state)) > 1:
        # Save the state before anyone moves. C collision counts become 0/1.
        boards.append((_board_view(state) != 0).astype(np.uint8))
        positions = np.full((players, 3), -1, dtype=np.int16)
        for player in alive:
            positions[player] = _parts(state.players[player])
        heads.append(positions)

        for player in step(state, agents):
            death_turns[player] = turn + 1
        turn += 1

    death_turns[alive] = turn + 1

    # Later deaths rank higher. Players dying together share the average rank.
    ranks = np.array([
        1 + np.count_nonzero(death_turns > death)
        + (np.count_nonzero(death_turns == death) - 1) / 2
        for death in death_turns
    ], dtype=np.float32)
    player_ids = np.asarray(player_ids, dtype=np.uint8)

    # Sample i uses boards[board_indices[i]] and heads[board_indices[i]].
    # Its own head is heads[board_indices[i], player_ids[i]].
    # Other living heads have a different player ID and row != -1.
    # Directions: south=0, west=1, north=2, east=3. Dead heads are (-1, -1, -1).
    return {
        "boards": np.asarray(boards, dtype=np.uint8),
        "heads": np.asarray(heads, dtype=np.int16),
        "board_indices": np.asarray(board_indices, dtype=np.int32),
        "player_ids": player_ids,
        "moves": np.asarray(moves, dtype=np.uint8),
        "ranks": ranks[player_ids],
        "seed": np.int64(seed),
        "teacher": np.array(teacher.__module__),
    }


def save_game(seed, output):
    path = output / f"game_{seed:06d}.npz"
    if path.exists():
        raise FileExistsError(f"{path} already exists")

    data = generate_game(seed)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **data)
    temporary.replace(path)
    return path.name, len(data["moves"])


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    seeds = [seed for seed in range(FIRST_SEED, FIRST_SEED + GAMES)
             if not (OUTPUT / f"game_{seed:06d}.npz").exists()]
    if not seeds:
        return

    total = 0
    with ProcessPoolExecutor(max_workers=min(WORKERS, len(seeds))) as pool:
        jobs = [pool.submit(save_game, seed, OUTPUT) for seed in seeds]
        for job in as_completed(jobs):
            name, samples = job.result()
            total += samples
            print(f"{name}: {samples} samples ({total} total)", flush=True)


if __name__ == "__main__":
    main()
