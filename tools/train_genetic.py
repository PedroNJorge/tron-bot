"""Train the Tron CNN with a genetic algorithm.

The network architecture comes from the merged Keras model builders
(`local_global` or `baseline`).  Only the weights evolve; the topology is fixed
for a run.

At the end of every generation this program writes:

* ``genetic_checkpoints/gen_XXXXXX.npz`` -- every individual of that generation
  together with its fitness, the generation number and the RNG seed.
* ``cnngenetic.npz`` -- the best individual's weights (and arch/board metadata).

If a checkpoint exists the program resumes from the newest one.  ``--fresh``
moves existing checkpoints to a timestamped backup directory and starts from
random weights.

A 100-individual checkpoint is roughly 100 MB.  Use ``--keep-checkpoints N``
to keep only the newest N generation files.

Typical use::

    python tools/train_genetic.py
    python tools/train_genetic.py --generations 50 --workers 6
    python tools/train_genetic.py --fresh --seed 7

The 17-player games use ``tools/runner.py`` and therefore need ``libtron.so``
built first (``make`` on Linux/macOS, or the equivalent DLL build on Windows).
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
for _path in (str(ROOT), str(TOOLS)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from collections import deque

MOVES = ("forward", "left", "right")
MAX_PLAYERS = 20
DEFAULT_ARCH = "local_global"
DEFAULT_BOARD_SIZE = 128


def _resolve_arch(arch, board_size):
    if arch == "baseline":
        if board_size != 128:
            raise ValueError("baseline architecture only supports board_size=128")
        from learning.baseline_encoding import encode_input
        from learning.networks.baseline import build_cnn
        return {
            "name": "baseline",
            "board_size": 128,
            "channels": 5,
            "encode_input": encode_input,
            "build_cnn": build_cnn,
        }
    if arch == "local_global":
        if board_size not in (32, 64, 128):
            raise ValueError("local_global supports board_size 32, 64, or 128")
        from learning.encoding import encode_input
        from learning.networks.local_global import build_cnn
        return {
            "name": "local_global",
            "board_size": board_size,
            "channels": 2,
            "encode_input": encode_input,
            "build_cnn": build_cnn,
        }
    raise ValueError(f"unknown arch: {arch}")


def board_shape(arch, board_size):
    spec = _resolve_arch(arch, board_size)
    return (spec["board_size"], spec["board_size"], spec["channels"])


# ---------------------------------------------------------------------------
# Weight templates and Keras-model inference
# ---------------------------------------------------------------------------

_MODEL = None
_MODEL_SPEC = None


def _build_model(arch, board_size):
    spec = _resolve_arch(arch, board_size)
    model = spec["build_cnn"]()
    # Ensure variable-size architectures build weights for the requested size.
    model(np.zeros((1, spec["board_size"], spec["board_size"], spec["channels"]), dtype=np.float32), training=False)
    return model, spec


def _get_model(arch, board_size):
    global _MODEL, _MODEL_SPEC
    if _MODEL is None or _MODEL_SPEC != (arch, board_size):
        _MODEL, spec = _build_model(arch, board_size)
        _MODEL_SPEC = (spec["name"], spec["board_size"])
    return _MODEL


def weight_shapes(arch=DEFAULT_ARCH, board_size=DEFAULT_BOARD_SIZE):
    model, _spec = _build_model(arch, board_size)
    return [np.asarray(w).shape for w in model.get_weights()]


def random_weights(rng, model_or_shapes, arch=DEFAULT_ARCH, board_size=DEFAULT_BOARD_SIZE):
    """Random initial weights. Pass a Keras model for name-aware init, or shapes list."""
    if hasattr(model_or_shapes, "weights"):
        model = model_or_shapes
        weights = []
        for var in model.weights:
            shape = tuple(int(x) for x in var.shape)
            name = var.name.lower()
            if len(shape) <= 1:
                if "gamma" in name or "moving_variance" in name or "variance" in name:
                    weights.append(np.ones(shape, dtype=np.float32))
                else:
                    weights.append(np.zeros(shape, dtype=np.float32))
            else:
                fan_in = int(np.prod(shape[:-1]))
                fan_out = int(shape[-1])
                limit = np.sqrt(6.0 / max(1, fan_in + fan_out))
                weights.append(rng.uniform(-limit, limit, size=shape).astype(np.float32))
        return weights
    # fallback: shapes
    shapes = model_or_shapes
    weights = []
    for shape in shapes:
        shape = tuple(int(x) for x in shape)
        if len(shape) <= 1:
            weights.append(np.zeros(shape, dtype=np.float32))
        else:
            fan_in = int(np.prod(shape[:-1]))
            fan_out = int(shape[-1])
            std = np.sqrt(2.0 / max(1, fan_in + fan_out))
            weights.append((rng.standard_normal(shape) * std).astype(np.float32))
    return weights


def predict(inputs, model):
    """Return policy logits and value for one encoded board."""
    out = model(np.asarray(inputs, dtype=np.float32)[None], training=False)
    if isinstance(out, dict):
        policy = np.asarray(out["policy"], dtype=np.float32)[0]
        value = float(np.asarray(out["value"], dtype=np.float32).reshape(-1)[0])
    else:
        policy = np.asarray(out[0], dtype=np.float32)[0]
        value = float(np.asarray(out[1], dtype=np.float32).reshape(-1)[0])
    return policy, value


DIRS = ((1, 0), (0, -1), (-1, 0), (0, 1))


def _area_has_opponent(board, position, opponent_heads):
    """Return True if any living opponent head borders the player's reachable area."""
    size = board.shape[0]
    row, column = int(position[0]), int(position[1])
    if row < 0 or column < 0 or row >= size or column >= size:
        return False

    opp = np.zeros((size, size), dtype=np.bool_)
    has_opp = False
    for orow, ocol, _direction in opponent_heads:
        if orow == -1:
            continue
        if 0 <= orow < size and 0 <= ocol < size:
            opp[orow, ocol] = True
            has_opp = True
    if not has_opp:
        return False

    visited = np.zeros((size, size), dtype=np.bool_)
    q = deque([(row, column)])
    visited[row, column] = True
    while q:
        y, x = q.popleft()
        for dy, dx in DIRS:
            ny = (y + dy) % size
            nx = (x + dx) % size
            if opp[ny, nx]:
                return True
            if visited[ny, nx] or board[ny, nx]:
                continue
            visited[ny, nx] = True
            q.append((ny, nx))
    return False


def _filler_move(board, position, opponent_heads):
    from agents.filler import play as filler_play

    return filler_play(board, position, opponent_heads)


def _crop_center(inputs, size):
    if inputs.shape[0] == size and inputs.shape[1] == size:
        return inputs
    if size > inputs.shape[0] or size > inputs.shape[1]:
        raise ValueError(f"input crop size {size} is larger than board {inputs.shape[:2]}")
    center = inputs.shape[0] // 2
    start = center - size // 2
    end = start + size
    return inputs[start:end, start:end]


def make_player(weights, mode="cnn", arch=DEFAULT_ARCH, board_size=DEFAULT_BOARD_SIZE):
    """Build a CNN player; mode='cnn_filler' uses filler when area is uncontested."""
    if mode not in ("cnn", "cnn_filler"):
        raise ValueError(f"unknown player mode: {mode}")
    spec = _resolve_arch(arch, board_size)
    model = _get_model(spec["name"], spec["board_size"])
    model.set_weights(weights)
    encode = spec["encode_input"]

    def play(board, position, opponent_heads):
        if mode == "cnn_filler" and not _area_has_opponent(board, position, opponent_heads):
            return _filler_move(board, position, opponent_heads)

        inputs = encode(board, position, opponent_heads)
        inputs = _crop_center(inputs, spec["board_size"])
        center = inputs.shape[0] // 2
        legal = (
            inputs[center - 1, center, 0] == 0,
            inputs[center, center - 1, 0] == 0,
            inputs[center, center + 1, 0] == 0,
        )
        if not any(legal):
            return MOVES[0]

        policy, _value = predict(inputs, model)
        return MOVES[int(np.argmax(np.where(legal, policy, -np.inf)))]

    return play


# ---------------------------------------------------------------------------
# Fitness
# ---------------------------------------------------------------------------

def normalized_ranks(death_turns):
    """Map death turns to [0, 1], where 1 is the best (latest) death.

    Players dying on the same turn share their average rank, matching the rank
    calculation in tools/gen_dataset.py.
    """
    deaths = np.asarray(death_turns, dtype=np.float64)
    count = len(deaths)
    if count <= 1:
        return np.ones(count, dtype=np.float32)

    greater = (deaths[:, None] < deaths[None, :]).sum(axis=1)
    equal = (deaths[:, None] == deaths[None, :]).sum(axis=1)
    ranks = 1.0 + greater + (equal - 1.0) / 2.0
    return (1.0 - (ranks - 1.0) / (count - 1.0)).astype(np.float32)


_LIBTRON = None
_LIBTRON_FUNCS = None


def _libtron():
    global _LIBTRON, _LIBTRON_FUNCS
    if _LIBTRON_FUNCS is not None:
        return _LIBTRON_FUNCS
    import ctypes as ct
    from pathlib import Path
    from conversion import State as CState

    lib_path = Path(__file__).resolve().parent.parent / "libtron.so"
    lib = ct.CDLL(str(lib_path))
    lib.isolated_survival_scores.argtypes = [ct.POINTER(CState), ct.POINTER(ct.c_int * MAX_PLAYERS)]
    lib.isolated_survival_scores.restype = ct.c_int
    lib.evaluate_isolated_chamber_fill.argtypes = [((ct.c_ubyte * 128) * 128), ct.c_int, ct.c_int]
    lib.evaluate_isolated_chamber_fill.restype = ct.c_int
    _LIBTRON = lib
    _LIBTRON_FUNCS = lib
    return lib


def _estimate_survival_scores(state):
    import ctypes as ct
    lib = _libtron()
    scores = (ct.c_int * MAX_PLAYERS)()
    for i in range(MAX_PLAYERS):
        scores[i] = -1
    isolated = lib.isolated_survival_scores(ct.byref(state), ct.byref(scores))
    if isolated == 1:
        return True, [int(scores[i]) for i in range(MAX_PLAYERS)]
    # Not fully isolated: estimate each alive player's own-area survival as fallback.
    out = [-1] * MAX_PLAYERS
    for player in range(MAX_PLAYERS):
        if not (state.playern & (1 << player)):
            continue
        packed = state.players[player]
        row = packed & 127
        column = (packed >> 8) & 127
        score = lib.evaluate_isolated_chamber_fill(state.board, row, column)
        out[player] = max(0, int(score))
    return False, out


def _play_game(weights_list, game_seed, max_turns, mode="cnn", early_stop_isolated=False,
               early_stop_interval=32, early_stop_min_turn=64, early_stop_win_bonus=0.0,
               arch=DEFAULT_ARCH, board_size=DEFAULT_BOARD_SIZE):
    try:
        import runner
    except OSError as exc:
        raise RuntimeError(
            "Could not load libtron.so. Build the simulator first (make)."
        ) from exc

    random.seed(game_seed)
    agents = [make_player(weights, mode=mode, arch=arch, board_size=board_size) for weights in weights_list]
    death_turns = [-1] * len(agents)
    early_stopped = {"done": False}

    def on_turn(turn, state, dead):
        for player in dead:
            death_turns[player] = turn
        if early_stopped["done"]:
            return True
        if not early_stop_isolated:
            return False
        if turn < early_stop_min_turn:
            return False
        alive_count = len([i for i in range(len(agents)) if state.playern & (1 << i)])
        if alive_count <= 1:
            return False
        if early_stop_interval > 1 and (turn % early_stop_interval) != 0:
            return False
        isolated, estimates = _estimate_survival_scores(state)
        if isolated:
            for player in range(len(agents)):
                if state.playern & (1 << player):
                    death_turns[player] = turn + max(0, estimates[player])
            early_stopped["done"] = True
            return True
        return False

    alive, turns, state = runner.play_game(
        agents, max_turns=max_turns, on_turn=on_turn
    )

    # Survivors: if isolated-early-stopped, on_turn already assigned estimates.
    # Otherwise, break ties using chamber survival estimate.
    if not early_stopped["done"]:
        _, estimates = _estimate_survival_scores(state)
        for player in alive:
            death_turns[player] = turns + 1 + max(0, estimates[player])

    for player, death in enumerate(death_turns):
        if death < 0:
            death_turns[player] = turns + 1

    fitness = normalized_ranks(death_turns)
    if early_stop_win_bonus > 0.0 and turns < max_turns:
        best = int(np.argmax(death_turns))
        # Reward earlier decisive wins (including isolated early stops): bonus scales down
        # as the game end approaches max_turns.
        bonus = early_stop_win_bonus * max(0, max_turns - turns) / max(1, max_turns)
        fitness[best] = float(min(1.0 + early_stop_win_bonus, fitness[best] + bonus))
    return fitness, turns


def _play_task(task):
    (game_index, indices, weights_list, game_seed, max_turns, mode,
     early_stop_isolated, early_stop_interval, early_stop_min_turn,
     early_stop_win_bonus, arch, board_size) = task
    fitness, turns = _play_game(
        weights_list, game_seed, max_turns, mode=mode,
        early_stop_isolated=early_stop_isolated,
        early_stop_interval=early_stop_interval,
        early_stop_min_turn=early_stop_min_turn,
        early_stop_win_bonus=early_stop_win_bonus,
        arch=arch, board_size=board_size,
    )
    return game_index, indices, fitness, turns


def make_matchups(population_size, games_per_individual, players, rng):
    """Build 17-player games that cover every individual fairly.

    Each game has distinct individuals.  When the population is not a multiple
    of the player count, the final game is filled from the least-used
    individuals, so a few individuals may play one extra game.  Fitness is
    averaged over appearances.
    """
    if not 2 <= players <= MAX_PLAYERS:
        raise ValueError(f"players must be between 2 and {MAX_PLAYERS}")
    if population_size < players:
        raise ValueError("population must be at least as large as the player count")
    if games_per_individual < 1:
        raise ValueError("games_per_individual must be at least 1")

    appearances = np.zeros(population_size, dtype=np.int64)
    matchups = []
    while int(appearances.min()) < games_per_individual:
        order = rng.permutation(population_size).tolist()
        order.sort(key=lambda index: int(appearances[index]))
        game = order[:players]
        for index in game:
            appearances[index] += 1
        matchups.append(game)
    return matchups


def evaluate_population(population, matchups, seed, generation, max_turns, workers, mode="cnn",
                        early_stop_isolated=False, early_stop_interval=32, early_stop_min_turn=64,
                        early_stop_win_bonus=0.0, arch=DEFAULT_ARCH, board_size=DEFAULT_BOARD_SIZE):
    total = np.zeros(len(population), dtype=np.float64)
    counts = np.zeros(len(population), dtype=np.int64)
    turns_played = []
    tasks = []

    for game_index, indices in enumerate(matchups):
        game_seed = int(
            np.random.SeedSequence(
                [seed & 0xFFFFFFFF, generation & 0xFFFFFFFF, game_index & 0xFFFFFFFF]
            ).generate_state(1)[0]
        )
        weights_list = [population[index] for index in indices]
        tasks.append((game_index, indices, weights_list, game_seed, max_turns, mode,
                      early_stop_isolated, early_stop_interval, early_stop_min_turn,
                      early_stop_win_bonus, arch, board_size))

    def record(result):
        game_index, indices, fitness, turns = result
        for index, value in zip(indices, fitness):
            total[index] += float(value)
            counts[index] += 1
        turns_played.append(turns)
        print(
            f"  game {game_index + 1}/{len(tasks)}: {turns} turns, "
            f"best {float(np.max(fitness)):.3f}",
            flush=True,
        )

    if workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            record(_play_task(task))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futures = [pool.submit(_play_task, task) for task in tasks]
            for future in as_completed(futures):
                record(future.result())

    fitness = total / np.maximum(counts, 1)
    return fitness.astype(np.float32), turns_played


# ---------------------------------------------------------------------------
# Genetic operators
# ---------------------------------------------------------------------------

def clone_weights(weights):
    return [array.copy() for array in weights]


def _tournament(fitness, rng, size):
    candidates = rng.integers(0, len(fitness), size=size)
    best = int(candidates[0])
    for candidate in candidates[1:]:
        candidate = int(candidate)
        if fitness[candidate] > fitness[best]:
            best = candidate
    return best


def _crossover(first, second, rng):
    child = []
    for left, right in zip(first, second):
        mask = rng.random(left.shape) < 0.5
        child.append(np.where(mask, left, right).astype(np.float32))
    return child


def _mutate(weights, rng, rate, scale):
    for array in weights:
        mask = rng.random(array.shape) < rate
        count = int(mask.sum())
        if count == 0:
            continue
        sigma = scale * (float(np.std(array)) + 0.02)
        if sigma <= 0.0:
            continue
        noise = rng.standard_normal(count).astype(np.float32) * np.float32(sigma)
        array[mask] += noise
        np.clip(array, -10.0, 10.0, out=array)


def evolve(population, fitness, rng, elite, tournament_size, crossover_rate,
           mutation_rate, mutation_scale):
    size = len(population)
    elite = max(1, min(elite, size))
    order = np.argsort(-fitness, kind="stable")
    new_population = [
        clone_weights(population[int(index)]) for index in order[:elite]
    ]

    while len(new_population) < size:
        first = population[_tournament(fitness, rng, tournament_size)]
        second = population[_tournament(fitness, rng, tournament_size)]
        if rng.random() < crossover_rate:
            child = _crossover(first, second, rng)
        else:
            child = clone_weights(first)
        _mutate(child, rng, mutation_rate, mutation_scale)
        new_population.append(child)

    return new_population


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def save_checkpoint(path, generation, population, fitness, seed, arch=DEFAULT_ARCH, board_size=DEFAULT_BOARD_SIZE):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for model_index, weights in enumerate(population):
        for weight_index, array in enumerate(weights):
            arrays[f"model_{model_index:03d}_arr_{weight_index}"] = np.asarray(array)
    arrays["fitness"] = np.asarray(fitness, dtype=np.float32)
    arrays["generation"] = np.int64(generation)
    arrays["seed"] = np.int64(seed)
    arrays["population_size"] = np.int64(len(population))
    arrays["arch"] = np.array(arch)
    arrays["board_size"] = np.int64(board_size)
    arrays["n_weights"] = np.int64(len(population[0]) if population else 0)

    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(str(temporary), **arrays)
    temporary.replace(path)


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as data:
        generation = int(data["generation"])
        seed = int(data["seed"])
        population_size = int(data["population_size"])
        fitness = np.array(data["fitness"], dtype=np.float32, copy=True)
        arch = str(data["arch"]) if "arch" in data.files else "legacy"
        board_size = int(data["board_size"]) if "board_size" in data.files else 128

        n_arrays = int(data["n_weights"]) if "n_weights" in data.files else 0
        if n_arrays <= 0:
            while f"model_000_arr_{n_arrays}" in data.files:
                n_arrays += 1
        if n_arrays == 0:
            raise ValueError("checkpoint contains no model arrays")

        population = []
        for model_index in range(population_size):
            weights = []
            for weight_index in range(n_arrays):
                key = f"model_{model_index:03d}_arr_{weight_index}"
                weights.append(np.array(data[key], dtype=np.float32, copy=True))
            population.append(weights)

    return population, fitness, generation, seed, arch, board_size


def latest_checkpoint(directory):
    if not directory.exists():
        return None

    paths = [
        path for path in directory.glob("gen_*.npz")
        if ".tmp." not in path.name
    ]
    paths.sort(reverse=True)
    for path in paths:
        try:
            population, fitness, generation, seed, arch, board_size = load_checkpoint(path)
            return path, population, fitness, generation, seed, arch, board_size
        except Exception as exc:
            print(f"warning: could not load checkpoint {path}: {exc}")
    return None


def save_best(path, population, fitness, arch=DEFAULT_ARCH, board_size=DEFAULT_BOARD_SIZE):
    best_index = int(np.argmax(fitness))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    arrays = {f"arr_{i}": np.asarray(array) for i, array in enumerate(population[best_index])}
    arrays["arch"] = np.array(arch)
    arrays["board_size"] = np.int64(board_size)
    np.savez_compressed(str(temporary), **arrays)
    temporary.replace(path)
    return best_index


def archive_checkpoints(directory):
    """Move existing checkpoints aside before a --fresh run."""
    if not directory.exists():
        return
    paths = [
        path for path in directory.glob("gen_*.npz")
        if ".tmp." not in path.name
    ]
    if not paths:
        return

    backup = directory / time.strftime("before_fresh_%Y%m%d_%H%M%S")
    backup.mkdir(parents=True, exist_ok=True)
    for path in paths:
        path.replace(backup / path.name)
    print(f"warning: moved {len(paths)} old checkpoint(s) to {backup}")


def prune_checkpoints(directory, keep):
    if keep <= 0:
        return
    paths = [
        path for path in directory.glob("gen_*.npz")
        if ".tmp." not in path.name
    ]
    paths.sort()
    for path in paths[:-keep]:
        path.unlink()


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train the Tron CNN with a genetic algorithm.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--population", type=int, default=100,
                        help="individuals per generation")
    parser.add_argument("--generations", type=int, default=100,
                        help="number of generations to train")
    parser.add_argument("--players", type=int, default=17,
                        help="players in each evaluation game")
    parser.add_argument("--games-per-individual", type=int, default=1,
                        help="minimum games each individual plays per generation")
    parser.add_argument("--max-turns", type=int, default=2000,
                        help="turn cap for each game")
    parser.add_argument("--workers", type=int, default=0,
                        help="parallel game processes; 0 = min(8, CPU count)")
    parser.add_argument("--seed", type=int, default=0,
                        help="random seed for the initial population and games")
    parser.add_argument("--elite", type=int, default=4,
                        help="best individuals copied unchanged")
    parser.add_argument("--tournament", type=int, default=3,
                        help="tournament selection size")
    parser.add_argument("--crossover-rate", type=float, default=0.7,
                        help="probability of uniform crossover")
    parser.add_argument("--mutation-rate", type=float, default=0.02,
                        help="probability that a weight is mutated")
    parser.add_argument("--mutation-scale", type=float, default=0.1,
                        help="mutation sigma relative to each array's std")
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=ROOT / "genetic_checkpoints",
                        help="directory for per-generation checkpoints")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "cnngenetic.npz",
                        help="final best-model file")
    parser.add_argument("--keep-checkpoints", type=int, default=0,
                        help="0 keeps every generation (~100 MB each); "
                             "N keeps only the last N")
    parser.add_argument("--fresh", action="store_true",
                        help="back up existing checkpoints and start from random weights")
    parser.add_argument("--player-mode", choices=("cnn", "cnn_filler"), default="cnn",
                        help="how individuals play during evaluation: 'cnn' uses only the CNN; "
                             "'cnn_filler' uses filler when no opponent is in the player's area")
    parser.add_argument("--arch", choices=("local_global", "baseline"), default=DEFAULT_ARCH,
                        help="CNN architecture to evolve")
    parser.add_argument("--board-size", type=int, choices=(32, 64, 128), default=DEFAULT_BOARD_SIZE,
                        help="CNN input board size (crops centered view from the 128x128 game board)")
    parser.add_argument("--early-stop-isolated", action="store_true",
                        help="stop a game early when all alive players have disjoint reachable areas; "
                             "rank survivors by chamber survival estimate")
    parser.add_argument("--early-stop-interval", type=int, default=32,
                        help="check isolated early-stop every N turns")
    parser.add_argument("--early-stop-min-turn", type=int, default=64,
                        help="do not check isolated early-stop before this turn")
    parser.add_argument("--early-stop-win-bonus", type=float, default=0.0,
                        help="extra fitness for the top-ranked player in any game that ends before max_turns, "
                             "scaled by how early it ended (0 disables)")
    parser.add_argument("--top-playoff", type=int, default=0,
                        help="after normal games, run an extra playoff among top N individuals by preliminary fitness; "
                             "playoff fitness replaces their fitness for selection (0 disables)")
    parser.add_argument("--top-playoff-games", type=int, default=1,
                        help="minimum games per individual in the top playoff")
    return parser.parse_args(argv)


def validate(args):
    if args.population < 2:
        raise SystemExit("--population must be at least 2")
    if not 2 <= args.players <= MAX_PLAYERS:
        raise SystemExit(f"--players must be between 2 and {MAX_PLAYERS}")
    if args.population < args.players:
        raise SystemExit("--population must be at least --players")
    if args.games_per_individual < 1:
        raise SystemExit("--games-per-individual must be at least 1")
    if args.max_turns < 1:
        raise SystemExit("--max-turns must be at least 1")
    if args.generations < 1:
        raise SystemExit("--generations must be at least 1")
    if args.seed < 0:
        raise SystemExit("--seed must be non-negative")
    if args.elite < 1:
        raise SystemExit("--elite must be at least 1")
    if args.tournament < 1:
        raise SystemExit("--tournament must be at least 1")
    if not 0.0 <= args.crossover_rate <= 1.0:
        raise SystemExit("--crossover-rate must be between 0 and 1")
    if not 0.0 <= args.mutation_rate <= 1.0:
        raise SystemExit("--mutation-rate must be between 0 and 1")
    if args.mutation_scale < 0.0:
        raise SystemExit("--mutation-scale must be non-negative")
    if args.workers < 0:
        raise SystemExit("--workers must be non-negative")
    if args.keep_checkpoints < 0:
        raise SystemExit("--keep-checkpoints must be non-negative")
    if args.early_stop_interval < 1:
        raise SystemExit("--early-stop-interval must be at least 1")
    if args.early_stop_min_turn < 0:
        raise SystemExit("--early-stop-min-turn must be non-negative")
    if args.early_stop_win_bonus < 0.0:
        raise SystemExit("--early-stop-win-bonus must be non-negative")
    if args.top_playoff < 0:
        raise SystemExit("--top-playoff must be non-negative")
    if args.top_playoff_games < 1:
        raise SystemExit("--top-playoff-games must be at least 1")
    if args.top_playoff > 0 and args.top_playoff < args.players:
        raise SystemExit("--top-playoff must be 0 or at least --players")
    if args.arch == "baseline" and args.board_size != 128:
        raise SystemExit("--arch baseline only supports --board-size 128")
    if args.board_size not in (32, 64, 128):
        raise SystemExit("--board-size must be 32, 64, or 128")


def prepare(args):
    """Return (population to evaluate, generation number, seed, shapes)."""
    model, _spec = _build_model(args.arch, args.board_size)
    shapes = [np.asarray(w).shape for w in model.get_weights()]

    if args.fresh:
        archive_checkpoints(args.checkpoint_dir)
    else:
        loaded = latest_checkpoint(args.checkpoint_dir)
        if loaded is not None:
            path, population, fitness, generation, seed, ck_arch, ck_board_size = loaded
            shapes = [array.shape for array in population[0]]
            print(
                f"Resuming from {path} (generation {generation}, "
                f"{len(population)} individuals, seed {seed}, arch={ck_arch}, board_size={ck_board_size})"
            )
            if (ck_arch, ck_board_size) != (args.arch, args.board_size):
                raise SystemExit(
                    f"Checkpoint arch/board_size ({ck_arch}/{ck_board_size}) does not match "
                    f"requested ({args.arch}/{args.board_size}). Use --fresh or matching settings."
                )
            expected_shapes = [np.asarray(w).shape for w in model.get_weights()]
            if shapes != expected_shapes:
                raise SystemExit(
                    "Checkpoint weight shapes do not match selected architecture. Use --fresh."
                )
            if args.population != len(population):
                print(
                    f"warning: --population {args.population} ignored; "
                    f"checkpoint has {len(population)}"
                )
            if args.seed != seed:
                print(f"warning: --seed {args.seed} ignored; checkpoint uses {seed}")

            if generation >= args.generations:
                save_best(args.output, population, fitness, arch=args.arch, board_size=args.board_size)
                print(
                    f"Checkpoint is already at generation {generation}; "
                    f"best model saved to {args.output}"
                )
                return None, generation, seed, shapes

            next_generation = generation + 1
            rng = np.random.default_rng([seed, next_generation, 1])
            population = evolve(
                population, fitness, rng,
                args.elite, args.tournament, args.crossover_rate,
                args.mutation_rate, args.mutation_scale,
            )
            return population, next_generation, seed, shapes

    rng = np.random.default_rng(args.seed)
    population = [
        random_weights(rng, model) for _ in range(args.population)
    ]
    return population, 1, args.seed, shapes


def main(argv=None):
    args = parse_args(argv)
    validate(args)

    workers = args.workers or min(8, os.cpu_count() or 1)
    print("Tron CNN genetic algorithm")
    print(
        f"  population={args.population} generations={args.generations} "
        f"players={args.players} games/individual={args.games_per_individual}"
    )
    print(
        f"  max_turns={args.max_turns} workers={workers} "
        f"checkpoints={args.checkpoint_dir}"
    )
    print(f"  output={args.output}")
    print(f"  player_mode={args.player_mode}")
    print(f"  arch={args.arch} board_size={args.board_size}")
    print(
        f"  early_stop_isolated={args.early_stop_isolated} "
        f"interval={args.early_stop_interval} min_turn={args.early_stop_min_turn} "
        f"win_bonus={args.early_stop_win_bonus}"
    )
    print(f"  top_playoff={args.top_playoff} top_playoff_games={args.top_playoff_games}")

    try:
        population, start_generation, seed, shapes = prepare(args)
    except KeyboardInterrupt:
        print("\nInterrupted before training started.")
        return 130

    if population is None:
        return 0

    print(f"  weight shapes: {[tuple(shape) for shape in shapes]}")

    try:
        for generation in range(start_generation, args.generations + 1):
            started = time.perf_counter()
            rng = np.random.default_rng([seed, generation, 0])
            matchups = make_matchups(
                len(population), args.games_per_individual, args.players, rng
            )
            print(
                f"\nGeneration {generation}/{args.generations}: "
                f"{len(population)} individuals, {len(matchups)} games"
            )

            fitness, turns_played = evaluate_population(
                population, matchups, seed, generation, args.max_turns, workers, args.player_mode,
                args.early_stop_isolated, args.early_stop_interval, args.early_stop_min_turn,
                args.early_stop_win_bonus, args.arch, args.board_size
            )

            if args.top_playoff > 0:
                top_n = min(args.top_playoff, len(population))
                top_indices = np.argsort(-fitness, kind="stable")[:top_n].tolist()
                playoff_rng = np.random.default_rng([seed, generation, 2])
                playoff_matchups = make_matchups(top_n, args.top_playoff_games, args.players, playoff_rng)
                # map local playoff indices to population indices
                playoff_matchups = [[top_indices[i] for i in game] for game in playoff_matchups]
                print(
                    f"  top playoff: {top_n} individuals, {len(playoff_matchups)} games"
                )
                playoff_fitness, playoff_turns = evaluate_population(
                    population, playoff_matchups, seed, generation + 100000, args.max_turns, workers,
                    args.player_mode, args.early_stop_isolated, args.early_stop_interval,
                    args.early_stop_min_turn, args.early_stop_win_bonus, args.arch, args.board_size
                )
                # Rerank only within the playoff group: assign playoff participants
                # the preliminary top-N fitness slots in playoff order, so they stay
                # above non-participants while preserving fitness scale.
                top_slots = np.sort(fitness[top_indices])[::-1]
                playoff_order = sorted(
                    top_indices,
                    key=lambda idx: (-float(playoff_fitness[idx]), top_indices.index(idx)),
                )
                for slot, idx in zip(top_slots, playoff_order):
                    fitness[idx] = float(slot)
                turns_played.extend(playoff_turns)

            checkpoint_path = (
                args.checkpoint_dir / f"gen_{generation:06d}.npz"
            )
            save_checkpoint(
                checkpoint_path, generation, population, fitness, seed,
                arch=args.arch, board_size=args.board_size
            )
            best_index = save_best(args.output, population, fitness, arch=args.arch, board_size=args.board_size)
            prune_checkpoints(args.checkpoint_dir, args.keep_checkpoints)

            elapsed = time.perf_counter() - started
            size_mb = checkpoint_path.stat().st_size / (1024 * 1024)
            print(
                f"  fitness: best {fitness.max():.4f}, "
                f"mean {fitness.mean():.4f}, worst {fitness.min():.4f}"
            )
            print(f"  best individual: {best_index}")
            print(
                f"  turns: avg {np.mean(turns_played):.1f}, "
                f"min {min(turns_played)}, max {max(turns_played)}"
            )
            print(
                f"  saved {checkpoint_path} ({size_mb:.1f} MB) "
                f"and {args.output} in {elapsed:.1f}s"
            )

            if generation < args.generations:
                rng = np.random.default_rng([seed, generation + 1, 1])
                population = evolve(
                    population, fitness, rng,
                    args.elite, args.tournament, args.crossover_rate,
                    args.mutation_rate, args.mutation_scale,
                )
    except KeyboardInterrupt:
        print(
            "\nInterrupted. The last completed generation is checkpointed; "
            "run the same command to resume."
        )
        return 130

    print(f"\nDone. Best model saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
