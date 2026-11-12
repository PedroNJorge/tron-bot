"""Run games without a viewer and save one compressed NumPy file per game."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import random

import numpy as np

from runner import MAX_P, _alive, _board_view, _parts, default_starts, new_state, step
from agents.territory_chambers import play as teacher

GAMES = 100
FIRST_SEED = 0
PLAYERS = 17
MAX_TURNS = 2000
WORKERS = os.process_cpu_count() or 1
OUTPUT = Path(__file__).resolve().parent.parent / "datasets" / "territory_chambers"
MOVES = ("forward", "left", "right")


def generate_game(seed, players=PLAYERS, max_turns=MAX_TURNS):
    if not 2 <= players <= MAX_P or max_turns < 1:
        raise ValueError("Use 2 to 20 players and a positive turn limit")

    random.seed(seed)
    state = new_state(default_starts(players))
    boards, heads = [], []
    board_indices, player_ids, moves = [], [], []
    death_turns = np.full(players, max_turns + 1, dtype=np.int32)

    def recording_agent(player):
        def play(board, position, opponent_heads):
            move = teacher(board, position, opponent_heads)
            board_indices.append(turn)
            player_ids.append(player)
            moves.append(MOVES.index(move))
            return move
        return play

    agents = [recording_agent(player) for player in range(players)]

    for turn in range(max_turns):
        alive = _alive(state)
        if len(alive) <= 1:
            break

        # Save the state before anyone moves. C collision counts become 0/1.
        boards.append((_board_view(state) != 0).astype(np.uint8))
        positions = np.full((players, 3), -1, dtype=np.int16)
        for player in alive:
            positions[player] = _parts(state.players[player])
        heads.append(positions)

        for player in step(state, agents):
            death_turns[player] = turn + 1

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


def save_game(seed, output, max_turns):
    path = output / f"game_{seed:06d}.npz"
    if path.exists():
        raise FileExistsError(f"{path} already exists. Change FIRST_SEED or OUTPUT.")

    data = generate_game(seed, max_turns=max_turns)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **data)
    temporary.replace(path)
    return path.name, len(data["moves"])


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    seeds = range(FIRST_SEED, FIRST_SEED + GAMES)
    for seed in seeds:
        path = OUTPUT / f"game_{seed:06d}.npz"
        if path.exists():
            raise FileExistsError(f"{path} already exists. Change FIRST_SEED or OUTPUT.")

    total = 0
    with ProcessPoolExecutor(max_workers=min(WORKERS, GAMES)) as pool:
        jobs = [pool.submit(save_game, seed, OUTPUT, MAX_TURNS) for seed in seeds]
        for job in as_completed(jobs):
            name, samples = job.result()
            total += samples
            print(f"{name}: {samples} samples ({total} total)", flush=True)


if __name__ == "__main__":
    main()
