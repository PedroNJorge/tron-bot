#ifndef MCTS_H
#define MCTS_H

#include <stdint.h>

#include "../engine/game.h"
#include "../engine/net.h"

/*
 * Open-loop MCTS for player 0.
 *
 * A node is a history of OUR OWN moves; it never stores a board. Every
 * simulation copies the real root state, samples the opponents again at every
 * step and replays our moves on that fresh board.
 *
 * Moves: 0 = forward, 1 = left, 2 = right.
 * Values: [-1, 1], the normalised final rank 1 - 2 * (rank - 1) / (riders - 1).
 */

typedef struct mcts Mcts;

#define MCTS_TERMINAL 0   // the simulation ended and is already backed up
#define MCTS_NEEDS_EVAL 1 // evaluate *leaf, then call mcts_backup()

// riders = number of players at the start of a game. Returns NULL on failure.
Mcts *mcts_create(int max_nodes, float c_puct, uint64_t seed, int riders);
void mcts_destroy(Mcts *tree);

/* Opponent model used inside the search. The fitted rule is the default.
 *   OPPONENTS_UNIFORM: every opponent picks a free move at random
 *   OPPONENTS_FITTED:  the 9-feature softmax fitted on the tournament transcripts */
#define OPPONENTS_UNIFORM 0
#define OPPONENTS_FITTED 1
void mcts_set_opponents(Mcts *tree, int model);

/* Probabilities (forward, left, right) of the fitted rule for `player`; 0 for
 * blocked moves. Returns the number of free moves. */
int mcts_rule_probs(const State *state, int player, float probs[3]);
// Most probable move of the rule for player 0, so the rule can also be played as an agent.
int choose_rule_move(const State *state);

// Start a new search from the real state. The state is copied.
void mcts_reset(Mcts *tree, const State *root);

/*
 * External evaluator interface (for the neural network):
 *   if (mcts_select(tree, &leaf) == MCTS_NEEDS_EVAL)
 *       mcts_backup(tree, prior, value);
 * The first call after mcts_reset() returns the root itself, to get its prior.
 * Calling mcts_select() again before mcts_backup() returns -1.
 * prior = 3 non-negative weights (forward, left, right); NULL means uniform.
 */
int mcts_select(Mcts *tree, State *leaf);
void mcts_backup(Mcts *tree, const float prior[3], float value);

/* Search until either limit is hit, using a RANDOM value in place of the network
 * (a smoke test of the search, not a strong player).
 * A limit <= 0 is ignored, but one of them must be positive.
 * Returns the number of simulations done in this call. */
int mcts_run(Mcts *tree, int time_ms, int max_simulations);

/* Same as mcts_run, but leaves are evaluated by the network `net` (engine/net.h):
 * no Python in the loop. Returns the number of simulations done. */
int mcts_run_net(Mcts *tree, Net *net, int time_ms, int max_simulations);

// Most visited root move among those free on the real board.
int mcts_best_move(const Mcts *tree);

// Root statistics per move: visits, availability count, mean value.
void mcts_root_stats(const Mcts *tree, int visits[3], int available[3], float q[3]);
int mcts_node_count(const Mcts *tree);
// For tests: node/move pairs below the root chosen more often than available.
int mcts_inconsistent_stats(const Mcts *tree);
int mcts_max_depth(const Mcts *tree);

/* Value of a rider who dies this turn while `survivors` others live on and
 * `dying_with` others die on the same turn. */
float mcts_death_value(int survivors, int dying_with, int riders);

/* One-call agent used by play(). Keeps its own tree between calls (the tree is
 * reset every turn). Falls back to a safe move if the tree cannot be created. */
int choose_mcts_move(const State *state, int time_ms);

#endif
