#ifndef EVALUATION_H
#define EVALUATION_H

#include "utils.h"

// Count reachable free cells. An occupied starting cell is not counted.
// Returns -1 for invalid arguments.
int evaluate_reachable_space(const unsigned char board[BOARD_SIZE][BOARD_SIZE], int row, int column);

// Count free cells this player reaches before every other player.
// positions[player][0] = row, positions[player][1] = column.
// Tied cells do not count. Returns -1 for invalid arguments.
int evaluate_territory(const unsigned char board[BOARD_SIZE][BOARD_SIZE], const int positions[][2], int player_count,
                       int player);

/*
 * Score the board after one candidate move has already been applied.
 *
 * 1. Calculate Voronoi: which player has the shortest distance to each cell.
 *    Equal distances give the cell to nobody.
 * 2. Count our territory and create a temporary region containing only
 *    our territory and our head.
 * 3. Check whether removing our head disconnects that region.
 * 4. If it does not, return the normal territory count.
 * 5. If it does, keep the head blocked and run BFS from each free neighbor.
 *    Return the largest reachable branch instead of adding them together.
 */
int evaluate_articulated_territory(const unsigned char board[BOARD_SIZE][BOARD_SIZE], const int positions[][2],
                                   int player_count, int player);

#endif
