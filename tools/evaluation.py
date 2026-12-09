"""Shared seeded starts, finishing ranks, and CSV output for report evaluations."""

import csv
import random
from pathlib import Path

import numpy as np

from tools.runner import N, play_game

RESULTS = Path(__file__).resolve().parents[1] / "report" / "results"


def starts_for_seed(seed, players=17):
    rng = random.Random(seed)
    cells = rng.sample(range(N * N), players)
    return [(cell // N, cell % N, rng.randrange(4)) for cell in cells]


def evaluate_game(agents, starts):
    ranks = np.full(len(agents), np.nan)
    timings = {}

    def record_deaths(turn, state, dead):
        rank = state.playern.bit_count() + (len(dead) + 1) / 2
        ranks[dead] = rank

    alive, turns, _ = play_game(
        agents, starts=starts, max_turns=2000,
        timings=timings, on_turn=record_deaths,
    )
    ranks[alive] = (len(alive) + 1) / 2
    return ranks, turns, timings


def start_rows(seed, starts):
    return [
        {"seed": seed, "seat": seat, "row": row, "column": column, "heading": heading}
        for seat, (row, column, heading) in enumerate(starts)
    ]


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
