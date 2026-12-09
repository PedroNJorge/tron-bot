#ifndef BOTTLENECK_H
#define BOTTLENECK_H

#include "../engine/game.h"

// Override a base agent's relative move only for an admissible gate race.
// Replans every turn, does not modify state, and otherwise returns base_move.
int choose_bottleneck_move(const State *state, int base_move);

#endif
