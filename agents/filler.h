#ifndef FILLER_AGENT_H
#define FILLER_AGENT_H

#include "../engine/game.h"

// Player 0 chooses 0 = forward, 1 = left, 2 = right. Input is unchanged.
// Assumes no other players are inside the player's reachable area.
int choose_filler_move(const State *state);

// Returns 1 if any living opponent head is adjacent to player 0's reachable
// free-space area, meaning the area is shared/contested. Returns 0 if no
// opponent is in the area, or on invalid input.
int player_area_has_opponent(const State *state);

#endif
