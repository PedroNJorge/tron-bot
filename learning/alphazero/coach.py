"""Collect compact self-play records and encode training examples on demand."""

from pathlib import Path

import numpy as np

from learning.alphazero.game import PLAYERS
from learning.alphazero.mcts import MCTS


class SelfPlayExamples:
    """Indexed training examples with complete final rank values."""

    def __init__(self, game, history, final_values):
        self.game = game

        # These tuples share the recorded State objects. No canonical boards
        # are created here, and each player keeps their own pi and rank target.
        self.records = [
            (state, player, pi, final_values[player])
            for state, policies in history
            for player, pi in policies.items()
        ]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        state, player, pi, value = self.records[index]

        # NeuralNet.train requests only the indices of its current batch.
        # Return (canonical board, MCTS policy pi, actual final rank value).
        board = self.game.getCanonicalForm(state, player)
        return board, pi, value


def next_run_id(checkpoint_folder):
    """Return the next free run number from saved checkpoint names."""
    ids = []
    for path in Path(checkpoint_folder).glob('az_v*_*.keras'):
        try:
            ids.append(int(path.stem.split('_')[1][1:]))
        except ValueError:
            continue
    return max(ids, default=0) + 1


class Coach:
    def __init__(self, game, nnet, seed=None):
        self.game = game
        self.nnet = nnet
        self.rng = np.random.default_rng(seed)

    def executeEpisode(self, num_simulations=100, cpuct=1.0, max_turns=2000, max_children=0):
        """Return real-turn history and finalized rank values, without training.

        Each history entry is (State, {player: pi}). If the turn limit is
        reached, survivors share the average of the remaining ranks.
        """
        if max_turns < 1:
            raise ValueError('Expected at least one turn')

        state = self.game.getInitBoard()

        mcts = MCTS(
            self.game,
            self.nnet,
            num_simulations=num_simulations,
            cpuct=cpuct,
            max_children=max_children,
        )

        # One (real_state, policies_by_player) record per real turn.
        # Keep the shared State, not an encoded board for every player.
        # These are not the virtual paths explored by MCTS.
        history = []

        # Final rank targets in [-1, 1], keyed by player ID.
        # Filled as players die or the last survivor is determined.
        final_values = {}

        for _ in range(max_turns):
            if self.game.getGameEnded(state):
                break

            # policies[player] is pi: that player's MCTS action probabilities.
            policies = mcts.getActionProb(state)
            history.append((state, policies))

            actions = {}
            for player, policy in policies.items():
                actions[player] = int(
                    self.rng.choice(len(policy), p=policy)
                )

            next_state = self.game.getNextState(state, actions)

            final_values.update(
                self.game.getRewards(state, next_state)
            )

            state = next_state

        # Reaching the turn limit leaves the order of survivors unknown, so
        # they tie on the average of the ranks still available to them.
        survivors = self.game.getPlayers(state)
        if survivors:
            rank = (len(survivors) + 1) / 2
            value = 1 - 2 * (rank - 1) / (PLAYERS - 1)
            for player in survivors:
                final_values[player] = value

        return history, final_values

    def learn(self, iterations, games_per_iteration, num_simulations=100, checkpoint_folder='models', max_children=0):
        """Generate self-play games, train, and save one checkpoint per iteration.

        Every run gets a new global id, so earlier checkpoints are never
        overwritten. To continue from an interrupted run, start with --load.
        """
        if iterations < 1 or games_per_iteration < 1:
            raise ValueError('Iterations and games must be positive')

        run = next_run_id(checkpoint_folder)
        print(f'Run v{run:03d}', flush=True)

        for iteration in range(1, iterations + 1):
            filename = f'az_v{run:03d}_{iteration:03d}.keras'

            # Compact per-player records. Canonical boards are encoded later,
            # one training batch at a time.
            examples = SelfPlayExamples(self.game, [], {})

            for game_index in range(1, games_per_iteration + 1):
                print(
                    f'Iteration {iteration}, '
                    f'game {game_index}/{games_per_iteration}',
                    flush=True,
                )

                history, final_values = self.executeEpisode(
                    num_simulations=num_simulations,
                    max_children=max_children,
                )

                # Attach this game's final ranks before merging its records.
                episode = SelfPlayExamples(
                    self.game, history, final_values
                )
                examples.records.extend(episode.records)

            # Update the CNN after the current iteration's games are complete.
            self.nnet.train(examples)

            self.nnet.save_checkpoint(checkpoint_folder, filename)
