#include "utils.h"

static const int DY[4] = {1, 0, -1, 0};
static const int DX[4] = {0, -1, 0, 1};

static int inside_board(int row, int column) {
  return row >= 0 && row < BOARD_SIZE && column >= 0 && column < BOARD_SIZE;
}

int bfs_distances(const unsigned char board[BOARD_SIZE][BOARD_SIZE], int row, int column,
                  int distances[BOARD_SIZE][BOARD_SIZE]) {
  if (!board || !distances || !inside_board(row, column))
    return -1;

  for (int y = 0; y < BOARD_SIZE; y++)
    for (int x = 0; x < BOARD_SIZE; x++)
      distances[y][x] = -1;

  int queue[BOARD_SIZE * BOARD_SIZE];
  int head = 0;
  int tail = 0;
  int reachable = board[row][column] == 0;

  distances[row][column] = 0;
  queue[tail++] = row * BOARD_SIZE + column;

  while (head < tail) {
    int cell = queue[head++];
    int y = cell / BOARD_SIZE;
    int x = cell % BOARD_SIZE;

    for (int direction = 0; direction < 4; direction++) {
      int ny = (y + DY[direction] + BOARD_SIZE) % BOARD_SIZE;
      int nx = (x + DX[direction] + BOARD_SIZE) % BOARD_SIZE;

      if (board[ny][nx] || distances[ny][nx] != -1)
        continue;

      distances[ny][nx] = distances[y][x] + 1;
      queue[tail++] = ny * BOARD_SIZE + nx;
      reachable++;
    }
  }

  return reachable;
}

int voronoi(const unsigned char board[BOARD_SIZE][BOARD_SIZE], const int positions[][2], int player_count,
            int owner[BOARD_SIZE][BOARD_SIZE]) {
  if (!board || !positions || !owner || player_count <= 0)
    return -1;

  for (int player = 0; player < player_count; player++)
    if (!inside_board(positions[player][0], positions[player][1]))
      return -1;

  int best_distance[BOARD_SIZE][BOARD_SIZE];
  int distances[BOARD_SIZE][BOARD_SIZE];

  for (int y = 0; y < BOARD_SIZE; y++) {
    for (int x = 0; x < BOARD_SIZE; x++) {
      owner[y][x] = -1;
      best_distance[y][x] = -1;
    }
  }

  for (int player = 0; player < player_count; player++) {
    bfs_distances(board, positions[player][0], positions[player][1], distances);

    for (int y = 0; y < BOARD_SIZE; y++) {
      for (int x = 0; x < BOARD_SIZE; x++) {
        int distance = distances[y][x];

        if (board[y][x] || distance == -1)
          continue;

        if (best_distance[y][x] == -1 || distance < best_distance[y][x]) {
          best_distance[y][x] = distance;
          owner[y][x] = player;
        } else if (distance == best_distance[y][x]) {
          owner[y][x] = -2;
        }
      }
    }
  }

  return 0;
}
