#include "evaluation.h"

int evaluate_reachable_space(const unsigned char board[BOARD_SIZE][BOARD_SIZE], int row, int column) {
  int distances[BOARD_SIZE][BOARD_SIZE];
  return bfs_distances(board, row, column, distances);
}

int evaluate_territory(const unsigned char board[BOARD_SIZE][BOARD_SIZE], const int positions[][2],
                       int player_count, int player) {
  if (player < 0 || player >= player_count)
    return -1;

  int owner[BOARD_SIZE][BOARD_SIZE];
  if (voronoi(board, positions, player_count, owner) != 0)
    return -1;

  int territory = 0;
  for (int row = 0; row < BOARD_SIZE; row++)
    for (int column = 0; column < BOARD_SIZE; column++)
      if (owner[row][column] == player)
        territory++;

  return territory;
}
