"""Train the Tron CNN with a genetic algorithm.

The network keeps the exact architecture of ``cnn.npz``: three circular-padded
convolutions, two 2x2 max pools, one hidden Dense layer and the same
policy/value heads.  Only the weights evolve; the topology never changes.

At the end of every generation this program writes:

* ``genetic_checkpoints/gen_XXXXXX.npz`` -- every individual of that generation
  together with its fitness, the generation number and the RNG seed.
* ``cnngenetic.npz`` -- the best individual, in the same 12-array format used by
  ``learning.inference.load_weights``.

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

from learning.encoding import encode_input

MOVES = ("forward", "left", "right")
BOARD_SHAPE = (128, 128, 5)
MAX_PLAYERS = 20

# Shapes of the current three-convolution CNN.  They are also read from
# cnn.npz when it is available, so the GA follows the same size as that file.
DEFAULT_SHAPES = (
    (3, 3, 5, 16), (16,),
    (3, 3, 16, 32), (32,),
    (3, 3, 32, 16), (16,),
    (16384, 16), (16,),
    (16, 3), (3,),
    (16, 1), (1,),
)
N_WEIGHTS = len(DEFAULT_SHAPES)


# ---------------------------------------------------------------------------
# Weight templates and fast inference
# ---------------------------------------------------------------------------

def weight_shapes():
    """Return the 12 weight shapes, preferring cnn.npz as the template."""
    template = ROOT / "cnn.npz"
    if template.exists():
        try:
            with np.load(template, allow_pickle=False) as data:
                if len(data.files) == N_WEIGHTS:
                    return [data[f"arr_{index}"].shape for index in range(N_WEIGHTS)]
        except Exception as exc:  # corrupted/missing template is not fatal
            print(f"warning: could not read {template}: {exc}")
    return list(DEFAULT_SHAPES)


def random_weights(rng, shapes):
    """He-normal kernels and zero biases, with Glorot output heads."""
    weights = []
    for index, shape in enumerate(shapes):
        if len(shape) == 1:
            weights.append(np.zeros(shape, dtype=np.float32))
            continue

        fan_in = int(np.prod(shape[:-1]))
        fan_out = int(shape[-1])
        if index >= 8:
            # policy (16, 3) and value (16, 1) heads
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            array = rng.uniform(-limit, limit, size=shape)
        else:
            # ReLU conv/dense layers
            std = np.sqrt(2.0 / fan_in)
            array = rng.standard_normal(shape) * std
        weights.append(array.astype(np.float32))
    return weights


def _conv(inputs, kernel, bias):
    """Circular-padded 3x3 convolution followed by ReLU.

    This is a faster version of learning.inference._conv.  It accumulates the
    nine kernel offsets with BLAS matmuls, which is noticeably quicker for the
    128x128x16 -> 128x128x32 layer.
    """
    padded = np.pad(inputs, ((1, 1), (1, 1), (0, 0)), mode="wrap")
    height, width, _channels = inputs.shape
    output = np.zeros((height, width, kernel.shape[-1]), dtype=np.float32)
    for row in range(3):
        for column in range(3):
            output += padded[row:row + height, column:column + width] @ kernel[row, column]
    output += bias
    output = np.maximum(output, 0.0, out=output)
    return np.ascontiguousarray(output)


def _pool(inputs):
    height, width, channels = inputs.shape
    pooled = inputs.reshape(height // 2, 2, width // 2, 2, channels).max(axis=(1, 3))
    return np.ascontiguousarray(pooled)


def predict(inputs, weights):
    """Return policy logits and value for one encoded board."""
    x = np.asarray(inputs, dtype=np.float32)
    if x.shape != BOARD_SHAPE:
        raise ValueError(f"Expected a {BOARD_SHAPE} encoded board, got {x.shape}")

    x = _conv(x, weights[0], weights[1])
    x = _pool(_conv(x, weights[2], weights[3]))
    x = _pool(_conv(x, weights[4], weights[5]))
    x = np.maximum(x.reshape(-1) @ weights[6] + weights[7], 0.0)
    policy = x @ weights[8] + weights[9]
    value = float(np.tanh(x @ weights[10] + weights[11])[0])
    return policy, value


def make_player(weights):
    """Build the same legal-move-filtered CNN policy used by agents/cnn.py."""
    def play(board, position, opponent_heads):
        inputs = encode_input(board, position, opponent_heads)
        center = inputs.shape[0] // 2
        legal = (
            inputs[center - 1, center, 0] == 0,
            inputs[center, center - 1, 0] == 0,
            inputs[center, center + 1, 0] == 0,
        )
        if not any(legal):
            return MOVES[0]

        policy, _value = predict(inputs, weights)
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


def _play_game(weights_list, game_seed, max_turns):
    try:
        import runner
    except OSError as exc:
        raise RuntimeError(
            "Could not load libtron.so. Build the simulator first (make)."
        ) from exc

    random.seed(game_seed)
    agents = [make_player(weights) for weights in weights_list]
    death_turns = [-1] * len(agents)

    def on_turn(turn, _state, dead):
        for player in dead:
            death_turns[player] = turn

    alive, turns, _state = runner.play_game(
        agents, max_turns=max_turns, on_turn=on_turn
    )

    # Survivors (one winner, or everyone still alive at max_turns) rank last.
    for player in alive:
        death_turns[player] = turns + 1
    for player, death in enumerate(death_turns):
        if death < 0:
            death_turns[player] = turns + 1

    return normalized_ranks(death_turns), turns


def _play_task(task):
    game_index, indices, weights_list, game_seed, max_turns = task
    fitness, turns = _play_game(weights_list, game_seed, max_turns)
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


def evaluate_population(population, matchups, seed, generation, max_turns, workers):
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
        tasks.append((game_index, indices, weights_list, game_seed, max_turns))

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

def save_checkpoint(path, generation, population, fitness, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for model_index, weights in enumerate(population):
        for weight_index, array in enumerate(weights):
            arrays[f"model_{model_index:03d}_arr_{weight_index}"] = array
    arrays["fitness"] = np.asarray(fitness, dtype=np.float32)
    arrays["generation"] = np.int64(generation)
    arrays["seed"] = np.int64(seed)
    arrays["population_size"] = np.int64(len(population))

    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(str(temporary), **arrays)
    temporary.replace(path)


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as data:
        generation = int(data["generation"])
        seed = int(data["seed"])
        population_size = int(data["population_size"])
        fitness = np.array(data["fitness"], dtype=np.float32, copy=True)

        n_arrays = 0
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

    return population, fitness, generation, seed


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
            population, fitness, generation, seed = load_checkpoint(path)
            return path, population, fitness, generation, seed
        except Exception as exc:
            print(f"warning: could not load checkpoint {path}: {exc}")
    return None


def save_best(path, population, fitness):
    best_index = int(np.argmax(fitness))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(str(temporary), *population[best_index])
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
    parser.add_argument("--max-turns", type=int, default=3000,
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


def prepare(args):
    """Return (population to evaluate, generation number, seed, shapes)."""
    shapes = weight_shapes()

    if args.fresh:
        archive_checkpoints(args.checkpoint_dir)
    else:
        loaded = latest_checkpoint(args.checkpoint_dir)
        if loaded is not None:
            path, population, fitness, generation, seed = loaded
            shapes = [array.shape for array in population[0]]
            print(
                f"Resuming from {path} (generation {generation}, "
                f"{len(population)} individuals, seed {seed})"
            )
            if args.population != len(population):
                print(
                    f"warning: --population {args.population} ignored; "
                    f"checkpoint has {len(population)}"
                )
            if args.seed != seed:
                print(f"warning: --seed {args.seed} ignored; checkpoint uses {seed}")

            if generation >= args.generations:
                save_best(args.output, population, fitness)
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
        random_weights(rng, shapes) for _ in range(args.population)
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
                population, matchups, seed, generation, args.max_turns, workers
            )

            checkpoint_path = (
                args.checkpoint_dir / f"gen_{generation:06d}.npz"
            )
            save_checkpoint(
                checkpoint_path, generation, population, fitness, seed
            )
            best_index = save_best(args.output, population, fitness)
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
