#ifndef MINIMAX_AGENT_H
#define MINIMAX_AGENT_H

#include "../../engine/game.h"

/*
 * Depth-limited, iterative-deepening minimax agent. Player 0 is us.
 * Returns 0 = forward, 1 = left, 2 = right. Input is unchanged.
 * budget_ms is the wall-clock time the search may use.
 *
 * A dispatcher. If no opponent is close (isolated) it plays the chambers/parity move of
 * the current submission. Otherwise it runs an iterative-deepening alpha-beta search
 * against the nearest 1..k_max opponents until the budget is used up, and plays the best
 * move of the deepest completed depth.
 */
int choose_minimax_move(const State *state, int budget_ms);

/* Tunables (k_max 0..3 opponents modelled, near = distance for an opponent to count, max_depth); see minimax.c. */
void minimax_configure(int k_max, int near, int max_depth);

/* Diagnostics of the last contested search: deepest completed depth, opponents modelled, partial-depth answer used, nodes, ms. */
int minimax_last_depth(void);
int minimax_last_k(void);
int minimax_last_partial(void);
long minimax_last_nodes(void);
double minimax_last_ms(void);

/* Evaluation weight overrides (terr, reach, dist, risk, open); negative keeps the default, 0 switches a term off. */
void minimax_configure_weights(int terr, int reach, int dist, int risk, int open);

/* Time per move (ms) for the endgame filler used when nobody can reach us any more; 0 = one-move chambers agent. */
void minimax_configure_fill(int fill_ms);
int minimax_last_fill_depth(void);

/* Branch taken by the last choose_minimax_move(): 0 isolated, 1 contested, -1 none. */
int minimax_last_mode(void);

/* Fixed-depth search for tests and experiments; see minimax.c. Returns the best move or -1. */
int minimax_search(const State *state, int depth, int k, int prune, int *move_values, long *stats);

/* EXPERIMENTAL fixed-depth agent without time control; see minimax.c. */
int choose_minimax_fixed(const State *state, int depth, int k);

/* Inspection helper: nearest reachable opponents of player 0, see minimax.c. */
int minimax_select_opponents(const State *state, int max_k, int *players, int *dists, int *connected);

#endif