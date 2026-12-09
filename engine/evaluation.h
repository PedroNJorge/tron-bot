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

/*
 * Score one candidate position using rooms separated by articulation points.
 * Explore each room, then keep its best continuation instead of every branch.
 * Towards a battlefront, count the route across the room instead of all its cells.
 * The candidate head must be occupied. Inputs are unchanged. Invalid arguments return -1.
 */
int evaluate_chamber_territory(const unsigned char board[BOARD_SIZE][BOARD_SIZE],
                               const int positions[][2], int player_count, int player);

/*
 * Estimate how many moves a single isolated player can survive from (row, column)
 * using the chamber/articulation heuristic. Treats the player as alone on the board.
 * Returns -1 for invalid arguments.
 */
int evaluate_isolated_chamber_fill(const unsigned char board[BOARD_SIZE][BOARD_SIZE], int row, int column);

/*
 * If all alive players have disjoint reachable free-space regions, return 1 and
 * fill scores[player] with an isolated chamber survival estimate for each alive
 * player (others -1). If any free cell is reachable by two or more alive players,
 * return 0 and leave scores undefined. Returns -1 for invalid arguments.
 */
int isolated_survival_scores(const State *state, int scores[MAX_P]);

#endif
