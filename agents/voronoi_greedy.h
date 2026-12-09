#ifndef VORONOI_GREEDY_H
#define VORONOI_GREEDY_H

#include "../engine/game.h"

// Move (0 forward, 1 left, 2 right) for player 0: the one with the largest expected Voronoi area.
int choose_voronoi_greedy_move(State *state);

int voronoi_closed_pocket(State *state);
int voronoi_fill_move(State *state);

#endif
