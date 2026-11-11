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

int evaluate_articulated_territory(const unsigned char board[BOARD_SIZE][BOARD_SIZE],
                                  const int positions[][2], int player_count, int player) {
  if (player < 0 || player >= player_count)
    return -1;

  int owner[BOARD_SIZE][BOARD_SIZE];
  if (voronoi(board, positions, player_count, owner) != 0)
    return -1;

  int row = positions[player][0];
  int column = positions[player][1];
  if (!board[row][column])
    return -1;

  unsigned char region[BOARD_SIZE][BOARD_SIZE];
  int territory = 0;
  for (int y = 0; y < BOARD_SIZE; y++) {
    for (int x = 0; x < BOARD_SIZE; x++) {
      region[y][x] = owner[y][x] != player;
      territory += owner[y][x] == player;
    }
  }

  // The detector includes the starting head. Branch BFS must not cross it.
  region[row][column] = 1;
  unsigned char articulation[BOARD_SIZE][BOARD_SIZE];
  if (find_articulation_points(region, row, column, articulation) < 0)
    return -1;
  if (!articulation[row][column])
    return territory;

  int largest_branch = 0;
  for (int direction = 0; direction < 4; direction++) {
    ui next_row, next_column;
    move_xy(row, column, direction, &next_row, &next_column);
    if (region[next_row][next_column])
      continue;
    int size = evaluate_reachable_space(region, next_row, next_column);
    if (size < 0)
      return -1;
    if (size > largest_branch)
      largest_branch = size;
  }
  return largest_branch;
}
