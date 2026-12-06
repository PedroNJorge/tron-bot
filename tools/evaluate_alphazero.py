"""Compare two CNNs against the tournament heuristic agents."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from tensorflow import keras

import learning.layers
from agents import chambers_edges_parity, territory_articulation
from learning.encoding import encode_input
from runner import play_game

MOVES = ('forward', 'left', 'right')
NAMES = ('candidate', 'reference', 'chambers', 'articulation')


def cnn(path):
    model = keras.models.load_model(path, compile=False)

    def play(board, position, opponents):
        inputs = encode_input(board, position, opponents)
        center = inputs.shape[0] // 2
        legal = [
            inputs[center - 1, center, 0] == 0,
            inputs[center, center - 1, 0] == 0,
            inputs[center, center + 1, 0] == 0,
        ]
        logits = model(inputs[None], training=False)['policy'].numpy()[0]
        return MOVES[int(np.argmax(np.where(legal, logits, -np.inf)))]

    return play


def main():
    if len(sys.argv) != 3:
        raise SystemExit(
            'Usage: python tools/evaluate_alphazero.py CANDIDATE.keras REFERENCE.keras'
        )

    agents = [
        cnn(sys.argv[1]),
        cnn(sys.argv[2]),
        chambers_edges_parity.play,
        territory_articulation.play,
    ]
    results = [[] for _ in agents]

    for game in range(4):
        random.seed(42 + game)
        groups = [(player + game + 3) % 4 for player in range(17)]
        ranks = np.empty(17)

        def record_deaths(turn, state, dead):
            rank = state.playern.bit_count() + (len(dead) + 1) / 2
            for player in dead:
                ranks[player] = rank

        alive, turns, _ = play_game(
            [agents[group] for group in groups],
            max_turns=2000,
            on_turn=record_deaths,
        )

        # Survivors tie on the average of the ranks still available.
        ranks[alive] = (len(alive) + 1) / 2

        for player, group in enumerate(groups):
            results[group].append(ranks[player])

        print(f'Game {game + 1}/4: {turns} turns', flush=True)

    print('\nMean rank, lower is better:')
    for name, ranks in zip(NAMES, results):
        print(f'{name}: {np.mean(ranks):.2f}')


if __name__ == '__main__':
    main()
