#ifndef CHAMBERS_EDGES_PARITY_H
#define CHAMBERS_EDGES_PARITY_H

#include "../engine/game.h"

// Player 0 chooses 0 = forward, 1 = left, 2 = right. Input is unchanged.
// Prefer lower collision risk, then more parity-adjusted chamber cells,
// then more remaining free edges. Complete ties keep the first move.
int choose_chambers_edges_parity_move(const State *state);

<<<<<<< HEAD
// Chamber score of the position as it stands (player 0's head already on the board):
// cells player 0 can still fill by the parity/chamber estimate, and free edges via *edges (may be NULL).
int chambers_edges_parity_score(const State *state, int *edges);

#endif
=======
// Credit parity-adjusted cells in every chamber along the chosen path,
// including chambers leading to a battlefront. Other tie-breaks are unchanged.
int choose_chambers_full_rooms_move(const State *state);

// Fixed-depth minimax against the closest living opponents, using wrapped Manhattan distance.
// Other riders use the chamber policy. Everyone advances simultaneously. Input is unchanged.
int choose_chambers_minimax_move_with_opponents(const State *state, int depth, int n_opponents);

// full_rooms selects the leaf evaluation and no-search fallback only.
// Unbranched riders still use the original chamber policy in both variants.
int choose_chambers_minimax_move_mode(const State *state, int depth, int n_opponents,
                                    int full_rooms);

// Single-opponent minimax.
int choose_chambers_minimax_move(const State *state, int depth);

#endif
>>>>>>> main
