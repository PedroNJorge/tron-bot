#ifndef MCTS_VORONOI_H
#define MCTS_VORONOI_H

#include "../engine/game.h"

// Player 0 chooses 0 = forward, 1 = left, 2 = right. Opponents are modeled by
// Voronoi/BFS expansion from their current heads (not moved explicitly).
int choose_mcts_voronoi_move(const State *state);

#endif
