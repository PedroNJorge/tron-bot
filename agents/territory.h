#ifndef TERRITORY_AGENT_H
#define TERRITORY_AGENT_H

#include "../engine/game.h"

// Player 0 chooses 0 = forward, 1 = left, 2 = right. Input is unchanged.
int choose_territory_move(const State *state);

#endif
