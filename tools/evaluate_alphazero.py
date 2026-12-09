"""Compare two CNNs against the tournament heuristic agents."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from tensorflow import keras

import learning.layers
from agents import chambers_edges_parity, territory_articulation
from learning.encoding import encode_input
from tools.evaluation import RESULTS, evaluate_game, save_csv, start_rows, starts_for_seed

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or RESULTS / (args.candidate.stem + '.csv')

    agents = [
        cnn(args.candidate),
        cnn(args.reference),
        chambers_edges_parity.play,
        territory_articulation.play,
    ]
    rows, layouts = [], []

    for game in range(4):
        seed = 42 + game
        starts = starts_for_seed(seed)
        layouts.extend(start_rows(seed, starts))
        save_csv(output.with_name(output.stem + '_starts.csv'), layouts)
        groups = [(player + game + 3) % 4 for player in range(17)]
        ranks, turns, timings = evaluate_game([agents[group] for group in groups], starts)

        for player, group in enumerate(groups):
            rows.append({
                'seed': seed, 'seat': player, 'agent': NAMES[group],
                'model': str(args.candidate if group == 0 else args.reference) if group < 2 else '',
                'rank': float(ranks[player]), 'turns': turns,
                'decisions': len(timings[player]),
                'max_move_ms': round(1000 * max(timings[player]), 3),
            })
        save_csv(output, rows)

        print(f'Game {game + 1}/4: {turns} turns', flush=True)

    summary = [
        {'agent': name, 'riders': sum(row['agent'] == name for row in rows),
         'mean_rank': round(float(np.mean([row['rank'] for row in rows if row['agent'] == name])), 6)}
        for name in NAMES
    ]
    save_csv(output.with_name(output.stem + '_summary.csv'), summary)
    print('\nMean rank, lower is better:')
    for row in summary:
        print(f'{row["agent"]}: {row["mean_rank"]:.2f}')


if __name__ == '__main__':
    main()
