#include "utils.h"

static const int DY[4] = {1, 0, -1, 0};
static const int DX[4] = {0, -1, 0, 1};

static int inside_board(int row, int column) {
  return row >= 0 && row < BOARD_SIZE && column >= 0 && column < BOARD_SIZE;
}

int opponent_can_reach(const State *state, int row, int column) {
  if (!state || !inside_board(row, column) || state->board[row][column])
    return 0;

  const int turns[3] = {0, -1, 1};
  for (int player = 1; player < MAX_P; player++) {
    if (!(state->playern & (1u << player)))
      continue;

    ui packed = state->players[player];
    int heading = (packed >> 16) & 3;
    for (int move = 0; move < 3; move++) {
      int direction = (heading + turns[move] + 4) & 3;
      ui next_row, next_column;
      move_xy(packed & 127, (packed >> 8) & 127, direction, &next_row, &next_column);
      if (next_row == (ui)row && next_column == (ui)column)
        return 1;
    }
  }
  return 0;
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

  us distances[BOARD_SIZE][BOARD_SIZE];
  us queue[BOARD_SIZE * BOARD_SIZE];
  int head = 0, tail = 0;

  for (int y = 0; y < BOARD_SIZE; y++)
    for (int x = 0; x < BOARD_SIZE; x++)
      owner[y][x] = -1;

  // Start all riders at distance zero, including heads on occupied cells.
  for (int player = 0; player < player_count; player++) {
    int y = positions[player][0], x = positions[player][1];
    if (owner[y][x] == -1) {
      distances[y][x] = 0;
      owner[y][x] = player;
      queue[tail++] = y * BOARD_SIZE + x;
    } else {
      owner[y][x] = -2;
    }
  }

  while (head < tail) {
    int cell = queue[head++];
    int y = cell / BOARD_SIZE, x = cell % BOARD_SIZE;
    int next_distance = distances[y][x] + 1;
    int source = owner[y][x];

    for (int direction = 0; direction < 4; direction++) {
      int ny = (y + DY[direction] + BOARD_SIZE) % BOARD_SIZE;
      int nx = (x + DX[direction] + BOARD_SIZE) % BOARD_SIZE;
      if (board[ny][nx])
        continue;
      if (owner[ny][nx] == -1) {
        distances[ny][nx] = next_distance;
        owner[ny][nx] = source;
        queue[tail++] = ny * BOARD_SIZE + nx;
      } else if (distances[ny][nx] == next_distance && owner[ny][nx] != source) {
        // FIFO order finishes every equal-distance arrival before this cell spreads.
        owner[ny][nx] = -2;
      }
    }
  }

  for (int player = 0; player < player_count; player++) {
    int y = positions[player][0], x = positions[player][1];
    if (board[y][x])
      owner[y][x] = -1;
  }
  return 0;
}

int find_articulation_points(const unsigned char board[BOARD_SIZE][BOARD_SIZE], int row, int column,
                             unsigned char articulation[BOARD_SIZE][BOARD_SIZE]) {
  if (!board || !articulation || !inside_board(row, column))
    return -1;

  int discovery[BOARD_SIZE * BOARD_SIZE] = {0};
  int low[BOARD_SIZE * BOARD_SIZE];
  int parent[BOARD_SIZE * BOARD_SIZE];
  int stack[BOARD_SIZE * BOARD_SIZE];
  unsigned char next_direction[BOARD_SIZE * BOARD_SIZE] = {0};

  for (int y = 0; y < BOARD_SIZE; y++)
    for (int x = 0; x < BOARD_SIZE; x++)
      articulation[y][x] = 0;

  int start = row * BOARD_SIZE + column;
  int timer = 1;
  int size = 0;
  int root_children = 0;

  discovery[start] = low[start] = timer;
  parent[start] = -1;
  stack[size++] = start;

  while (size > 0) {
    int cell = stack[size - 1];
    int y = cell / BOARD_SIZE;
    int x = cell % BOARD_SIZE;

    if (next_direction[cell] < 4) {
      int direction = next_direction[cell]++;
      int ny = (y + DY[direction] + BOARD_SIZE) % BOARD_SIZE;
      int nx = (x + DX[direction] + BOARD_SIZE) % BOARD_SIZE;
      int neighbor = ny * BOARD_SIZE + nx;

      // Only our starting head may be an occupied cell.
      if (board[ny][nx] && neighbor != start)
        continue;

      if (discovery[neighbor] == 0) {
        parent[neighbor] = cell;
        discovery[neighbor] = low[neighbor] = ++timer;

        if (cell == start)
          root_children++;

        stack[size++] = neighbor;
      } else if (neighbor != parent[cell]) {
        // A connection back to an earlier cell.
        if (discovery[neighbor] < low[cell])
          low[cell] = discovery[neighbor];
      }
    } else {
      // All neighbors explored. Finish this cell and return to its parent.
      size--;
      int p = parent[cell];

      if (p == -1) {
        // The DFS root needs at least two independent branches.
        articulation[y][x] = root_children > 1;
      } else {
        if (low[cell] < low[p])
          low[p] = low[cell];

        // This branch cannot reach above its parent without passing through it.
        if (parent[p] != -1 && low[cell] >= discovery[p])
          articulation[p / BOARD_SIZE][p % BOARD_SIZE] = 1;
      }
    }
  }

  int count = 0;
  for (int y = 0; y < BOARD_SIZE; y++)
    for (int x = 0; x < BOARD_SIZE; x++)
      count += articulation[y][x];

  return count;
}
