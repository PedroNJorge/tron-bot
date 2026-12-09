"""Command-line entry point for AlphaZero self-play training."""

import argparse
import sys
from pathlib import Path

# Allow imports from the repository root when running from tools/.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tensorflow as tf

from learning.alphazero.coach import Coach
from learning.alphazero.game import TronGame
from learning.alphazero.NeuralNet import NeuralNet


def parse_args():
    parser = argparse.ArgumentParser(description='Train AlphaZero on simultaneous 17-player Tron.')
    parser.add_argument('--size', type=int, choices=(32, 64, 128), default=32)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--games', type=int, default=4)
    parser.add_argument('--simulations', type=int, default=100)
    parser.add_argument(
        '--max-children', type=int, default=0,
        help='Maximum distinct joint actions per search node (0 = unlimited)',
    )
    parser.add_argument('--checkpoints', default=str(ROOT / 'models'))
    parser.add_argument('--load', help='Optional .keras checkpoint to start from')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()

def main():
    args = parse_args()

    # Warn before loading the model if CUDA libraries were not found.
    if not tf.config.list_physical_devices('GPU'):
        print('WARNING: no GPU detected, using CPU', flush=True)

    game = TronGame(args.size, seed=args.seed)
    nnet = NeuralNet(game)

    # Start a new board size from the previous size's checkpoint.
    if args.load:
        path = Path(args.load)
        nnet.load_checkpoint(path.parent, path.name)
        print(f'Loaded {path}', flush=True)

    coach = Coach(game, nnet, seed=args.seed)
    coach.learn(
        iterations=args.iterations,
        games_per_iteration=args.games,
        num_simulations=args.simulations,
        checkpoint_folder=args.checkpoints,
        max_children=args.max_children,
    )

if __name__ == '__main__':
    main()
