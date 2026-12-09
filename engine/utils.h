#ifndef UTILS_H
#define UTILS_H

#include "game.h"

#define BOARD_SIZE 128

// Can a living opponent enter this free cell on its next move? Our player is 0.
int opponent_can_reach(const State *state, int row, int column);

/*
 * distances[row][column]:
 *   -1 = unreachable
 *    0 = starting cell
 *    1, 2, ... = distance in steps
 *
 * Returns the number of reachable free cells, or -1 for invalid arguments.
 * The starting cell may be occupied because it can contain a player's head.
 */
int bfs_distances(const unsigned char board[BOARD_SIZE][BOARD_SIZE], int row, int column,
                  int distances[BOARD_SIZE][BOARD_SIZE]);

/*
 * positions[player][0] = row
 * positions[player][1] = column
 *
 * owner[row][column]:
 *   -1 = occupied or unreachable
 *   -2 = equal arrival distance for multiple players
 *    0, 1, ... = player with the shortest distance
 *
 * Returns 0 on success, or -1 for invalid arguments.
 */
int voronoi(const unsigned char board[BOARD_SIZE][BOARD_SIZE], const int positions[][2], int player_count,
            int owner[BOARD_SIZE][BOARD_SIZE]);

/*
 * Find articulation points using DFS.
 * Start at (row, column), allowing the occupied head as the start.
 * Mark articulation points with 1, other cells with 0.
 * Return the number found, or -1 for invalid arguments.
 */
int find_articulation_points(const unsigned char board[BOARD_SIZE][BOARD_SIZE], int row, int column,
                             unsigned char articulation[BOARD_SIZE][BOARD_SIZE]);

#endif
