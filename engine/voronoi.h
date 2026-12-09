#ifndef VORONOI_H
#define VORONOI_H

#include <stdint.h>

#include "game.h"

#define VOR_TIE 250  // reached on the same step by two riders
#define VOR_FREE 251 // free, but nobody can reach it
#define VOR_WALL 255 // trail or head

/*
 * owner[cell] (cell = row * 128 + column) = index of the rider that reaches the cell first,
 * VOR_TIE, VOR_FREE or VOR_WALL. neighbours[p] has bit q set when the regions of p and q touch
 * (directly or through a tie line); pass NULL to skip it. Returns the cells owned by player 0.
 * Uses static buffers: one call at a time per process.
 */
int voronoi_map(const State *state, uint8_t owner[128 * 128], uint32_t neighbours[MAX_P]);

// Average microseconds of one voronoi_map call on this state, over `repeats` calls.
double voronoi_time_us(const State *state, int repeats);

#endif
