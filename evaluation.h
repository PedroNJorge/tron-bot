#ifndef EVALUATION_H
#define EVALUATION_H

#include "utils.h"

// Count reachable free cells. An occupied starting cell is not counted.
// Returns -1 for invalid arguments.
int evaluate_reachable_space(const unsigned char board[BOARD_SIZE][BOARD_SIZE], int row, int column);

// Count free cells this player reaches before every other player.
// positions[player][0] = row, positions[player][1] = column.
// Tied cells do not count. Returns -1 for invalid arguments.
int evaluate_territory(const unsigned char board[BOARD_SIZE][BOARD_SIZE], const int positions[][2],
                       int player_count, int player);

#endif
