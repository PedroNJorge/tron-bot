#include "filler.h"
#include "../engine/evaluation.h"
#include "../engine/utils.h"

#include <string.h>

/*
 * Score how well the area from (row, column) can be filled, assuming no other
 * players are inside it. Count reachable free cells with BFS. If the head is an
 * articulation point of that reachable region, only the largest branch can be
 * filled after committing to it, so return that branch size. Otherwise return
 * the full reachable count. Returns -1 for invalid arguments.
 */
static int evaluate_fill(const unsigned char board[BOARD_SIZE][BOARD_SIZE], int row, int column) {
  int distances[BOARD_SIZE][BOARD_SIZE];
  int reachable = bfs_distances(board, row, column, distances);
  if (reachable <= 0)
    return reachable;

  unsigned char region[BOARD_SIZE][BOARD_SIZE];
  for (int y = 0; y < BOARD_SIZE; y++)
    for (int x = 0; x < BOARD_SIZE; x++)
      region[y][x] = distances[y][x] == -1;

  // The head is the current position; treat it as blocked when measuring branches.
  region[row][column] = 1;

  unsigned char articulation[BOARD_SIZE][BOARD_SIZE];
  if (find_articulation_points(region, row, column, articulation) < 0)
    return reachable;
  if (!articulation[row][column])
    return reachable;

  int largest_branch = 0;
  for (int direction = 0; direction < 4; direction++) {
    ui next_row, next_column;
    move_xy(row, column, direction, &next_row, &next_column);
    if (region[next_row][next_column])
      continue;
    int size = evaluate_reachable_space(region, next_row, next_column);
    if (size < 0)
      return reachable;
    if (size > largest_branch)
      largest_branch = size;
  }
  return largest_branch;
}

// Count occupied neighbors around a cell. Used as a wall-hugging fill tiebreak.
static int blocked_neighbors(const unsigned char board[BOARD_SIZE][BOARD_SIZE], int row, int column) {
  int blocked = 0;
  for (int direction = 0; direction < 4; direction++) {
    ui next_row, next_column;
    move_xy(row, column, direction, &next_row, &next_column);
    blocked += board[next_row][next_column] != 0;
  }
  return blocked;
}

int player_area_has_opponent(const State *state) {
  if (!state || !(state->playern & 1u))
    return 0;

  ui packed = state->players[0];
  int row = packed & 127, column = (packed >> 8) & 127;

  int distances[BOARD_SIZE][BOARD_SIZE];
  if (bfs_distances(state->board, row, column, distances) < 0)
    return 0;

  unsigned char opp_head[BOARD_SIZE][BOARD_SIZE];
  memset(opp_head, 0, sizeof(opp_head));
  int opponent_count = 0;
  for (int player = 1; player < MAX_P; player++) {
    if (!(state->playern & (1u << player)))
      continue;
    ui opp = state->players[player];
    int orow = opp & 127, ocol = (opp >> 8) & 127;
    opp_head[orow][ocol] = 1;
    opponent_count++;
  }
  if (opponent_count == 0)
    return 0;

  for (int y = 0; y < BOARD_SIZE; y++) {
    for (int x = 0; x < BOARD_SIZE; x++) {
      if (distances[y][x] == -1)
        continue;
      // distances includes the start cell; only free reachable cells form the area.
      // The start is our own head and may be marked blocked in board.
      if (state->board[y][x] && !(y == row && x == column))
        continue;
      for (int direction = 0; direction < 4; direction++) {
        ui ny, nx;
        move_xy(y, x, direction, &ny, &nx);
        if (opp_head[ny][nx])
          return 1;
      }
    }
  }
  return 0;
}

int choose_filler_move(const State *state) {
  if (!state || !(state->playern & 1u))
    return 0;

  const int turns[3] = {0, -1, 1};
  ui packed = state->players[0];
  ui row = packed & 127, column = (packed >> 8) & 127;
  int heading = (packed >> 16) & 3;
  int best_move = 0, best_score = -1, best_hug = -1;

  for (int move = 0; move < 3; move++) {
    int direction = (heading + turns[move] + 4) & 3;
    ui next_row, next_column;
    move_xy(row, column, direction, &next_row, &next_column);
    if (state->board[next_row][next_column])
      continue;

    State next = *state;
    next.players[0] = next_row | (next_column << 8) | ((ui)direction << 16);
    next.board[next_row][next_column] = 1;

    int score = evaluate_fill(next.board, next_row, next_column);
    int hug = blocked_neighbors(next.board, next_row, next_column);

    if (score > best_score || (score == best_score && hug > best_hug)) {
      best_score = score;
      best_hug = hug;
      best_move = move;
    }
  }

  return best_move;
}
