"""Decoupled PUCT search with CNN evaluation for simultaneous Tron."""

import numpy as np


class Node:
    """Per-player action statistics for one game state."""

    def __init__(self):
        self.P = {}
        self.N = {}
        self.W = {}
        self.valid = {}
        # Store joint actions, not extra copies of the board.
        self.children = []


class MCTS:
    def __init__(self, game, nnet, num_simulations=100, cpuct=1.0, max_children=0):
        if num_simulations < 1:
            raise ValueError('Expected at least one simulation')
        if max_children < 0:
            raise ValueError('Expected a non-negative child limit')

        self.game = game
        self.nnet = nnet
        self.num_simulations = num_simulations
        self.cpuct = cpuct
        self.max_children = max_children
        self.nodes = {}

    def search(self, state):
        """Run one iteration, update the tree and return per-player values."""
        path = []

        while True:
            # Terminal state.
            if self.game.getGameEnded(state):
                values = {
                    player: 1.0
                    for player in self.game.getPlayers(state)
                }
                break

            key = self.game.stringRepresentation(state)

            # Expansion and CNN evaluation.
            if key not in self.nodes:
                node = Node()
                values = {}

                players = self.game.getPlayers(state)

                # One temporary batch: the same state from each living player's
                # perspective. These encoded boards are not stored in the tree.
                boards = np.stack([
                    self.game.getCanonicalForm(state, player)
                    for player in players
                ])
                policies, predicted_values = self.nnet.predict_batch(boards)

                # Batch row i belongs to players[i], even after players die.
                for player, policy, value in zip(players, policies, predicted_values):
                    valid = self.game.getValidMoves(state, player)

                    policy = policy * valid
                    if policy.sum() == 0:
                        policy = valid.astype(np.float32)
                    policy /= policy.sum()

                    node.P[player] = policy
                    node.N[player] = np.zeros_like(policy, dtype=np.int32)
                    node.W[player] = np.zeros_like(policy)
                    node.valid[player] = valid

                    values[player] = float(value)

                self.nodes[key] = node
                break

            # Selection.
            node = self.nodes[key]
            actions = {}
            scores = {}

            for player in self.game.getPlayers(state):
                visits = node.N[player]

                q = node.W[player] / np.maximum(visits, 1)

                u = (
                    self.cpuct
                    * node.P[player]
                    * np.sqrt(visits.sum() + 1)
                    / (1 + visits)
                )

                scores[player] = np.where(
                    node.valid[player],
                    q + u,
                    -np.inf,
                )

                actions[player] = int(np.argmax(scores[player]))

            if self.max_children and actions not in node.children:
                if len(node.children) < self.max_children:
                    node.children.append(actions.copy())
                else:
                    # Revisit an existing joint action using summed PUCT scores.
                    # This is a fixed-width heuristic, not independent DUCT.
                    actions = max(
                        node.children,
                        key=lambda child: sum(
                            scores[player][action]
                            for player, action in child.items()
                        ),
                    ).copy()

            # Simultaneous transition.
            next_state = self.game.getNextState(state, actions)
            rewards = self.game.getRewards(state, next_state)

            path.append((node, actions, rewards))
            state = next_state

        # Backpropagation.
        for node, actions, rewards in reversed(path):
            # Finalized rank values override predicted values.
            values.update(rewards)

            for player, action in actions.items():
                node.N[player][action] += 1
                node.W[player][action] += values[player]

        return values

    def getActionProb(self, state):
        """Return visit-based policies for living players at the root."""
        if self.game.getGameEnded(state):
            return {}

        for _ in range(self.num_simulations):
            self.search(state)

        key = self.game.stringRepresentation(state)
        node = self.nodes[key]
        policies = {}

        for player in self.game.getPlayers(state):
            counts = node.N[player].astype(np.float32)
            total = counts.sum()

            if total > 0:
                policies[player] = counts / total
            else:
                policies[player] = node.P[player].copy()

        return policies
