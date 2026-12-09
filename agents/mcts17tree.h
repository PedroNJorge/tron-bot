#ifndef MCTS17TREE_H
#define MCTS17TREE_H

#include "../engine/game.h"

// Player 0 chooses 0 = forward, 1 = left, 2 = right. Input is unchanged.
int choose_mcts17tree_move(const State *state);

#endif
