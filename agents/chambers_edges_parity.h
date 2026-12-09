#ifndef CHAMBERS_EDGES_PARITY_H
#define CHAMBERS_EDGES_PARITY_H

#include "../engine/game.h"

// Player 0 chooses 0 = forward, 1 = left, 2 = right. Input is unchanged.
// Prefer lower collision risk, then more parity-adjusted chamber cells,
// then more remaining free edges. Complete ties keep the first move.
int choose_chambers_edges_parity_move(const State *state);

// Chamber score of the position as it stands (player 0's head already on the board):
// cells player 0 can still fill by the parity/chamber estimate, and free edges via *edges (may be NULL).
int chambers_edges_parity_score(const State *state, int *edges);

#endif