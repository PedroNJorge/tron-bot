#include "evaluation.h"
#include <stdlib.h>
#include <string.h>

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

/*
 * Room traversal adapted from _explore_space() and max_articulated_space():
 * https://www.a1k0n.net/2010/03/04/google-ai-postmortem.html
 * https://github.com/a1k0n/tronbot/blob/a1k0nbot-2.18.2/cpp/MyTronBot.cc
 * Cells-only adaptation: local crossing distances, no parity or learned edge weights.
 */
#define REGION_CELLS (BOARD_SIZE * BOARD_SIZE)

typedef struct {
  int cells;
  int front;
} RoomScore;

typedef struct {
  const unsigned char (*board)[BOARD_SIZE];
  int player;
  int owner[BOARD_SIZE][BOARD_SIZE];
  unsigned char region[BOARD_SIZE][BOARD_SIZE];
  unsigned char articulation[BOARD_SIZE][BOARD_SIZE];
  unsigned char visited[BOARD_SIZE][BOARD_SIZE];
  int queue[REGION_CELLS];
  int distance[REGION_CELLS];
  int exits[4 * REGION_CELLS];
  int exit_distance[4 * REGION_CELLS];
  int exit_count;
} RoomSearch;

// Explore one room with BFS, recording doorways without crossing them.
static RoomScore explore_room(RoomSearch *search, int start) {
  RoomScore room = {0, 0};
  int head = 0, tail = 0;
  search->queue[tail++] = start;
  search->visited[start / BOARD_SIZE][start % BOARD_SIZE] = 1;
  search->distance[start] = 0;

  while (head < tail) {
    int cell = search->queue[head++];
    int row = cell / BOARD_SIZE, column = cell % BOARD_SIZE;
    room.cells += search->board[row][column] == 0;

    for (int direction = 0; direction < 4; direction++) {
      ui nr, nc;
      move_xy(row, column, direction, &nr, &nc);
      if (search->board[nr][nc])
        continue;
      if (search->owner[nr][nc] != search->player) {
        room.front = 1;
        continue;
      }
      if (search->visited[nr][nc])
        continue;

      int neighbor = nr * BOARD_SIZE + nc;
      if (search->articulation[row][column] || search->articulation[nr][nc]) {
        int exit = search->exit_count++;
        search->exits[exit] = neighbor;
        search->exit_distance[exit] = search->distance[cell] + 1;
      } else {
        search->visited[nr][nc] = 1;
        search->distance[neighbor] = search->distance[cell] + 1;
        search->queue[tail++] = neighbor;
      }
    }
  }
  return room;
}

// Each room is explored once. Parent frames keep their own exit ranges.
static RoomScore evaluate_room(RoomSearch *search, int start) {
  int first_exit = search->exit_count;
  RoomScore room = explore_room(search, start);
  int last_exit = search->exit_count;
  int best = -1, best_front = room.front;

  for (int i = first_exit; i < last_exit; i++) {
    int exit = search->exits[i];
    if (search->visited[exit / BOARD_SIZE][exit % BOARD_SIZE])
      continue;

    RoomScore child = evaluate_room(search, exit);
    // The child counts its entrance. Do not count that cell twice.
    int crossing = search->exit_distance[i] - 1;
    crossing += search->board[start / BOARD_SIZE][start % BOARD_SIZE] == 0;
    int score = child.cells + (child.front ? crossing : room.cells);
    if (score > best) {
      best = score;
      best_front = room.front || child.front;
    }
  }
  if (best == -1)
    return room;
  return (RoomScore){best, best_front};
}

int evaluate_chamber_territory(const unsigned char board[BOARD_SIZE][BOARD_SIZE],
                               const int positions[][2], int player_count, int player) {
  if (player < 0 || player >= player_count)
    return -1;

  RoomSearch *search = calloc(1, sizeof(*search));
  if (!search)
    return -1;
  if (voronoi(board, positions, player_count, search->owner) != 0) {
    free(search);
    return -1;
  }

  int row = positions[player][0], column = positions[player][1];
  if (!board[row][column]) {
    free(search);
    return -1;
  }
  search->board = board;
  search->player = player;
  for (int y = 0; y < BOARD_SIZE; y++)
    for (int x = 0; x < BOARD_SIZE; x++)
      search->region[y][x] = search->owner[y][x] != player;

  search->region[row][column] = 1;
  if (find_articulation_points(search->region, row, column, search->articulation) < 0) {
    free(search);
    return -1;
  }
  RoomScore result = evaluate_room(search, row * BOARD_SIZE + column);
  free(search);
  return result.cells;
}

int evaluate_isolated_chamber_fill(const unsigned char board[BOARD_SIZE][BOARD_SIZE], int row, int column) {
  if (!board || row < 0 || row >= BOARD_SIZE || column < 0 || column >= BOARD_SIZE)
    return -1;

  RoomSearch *search = calloc(1, sizeof(*search));
  if (!search)
    return -1;

  search->board = board;
  search->player = 0;
  // Single-player isolated area: every free cell is ours.
  memset(search->owner, 0, sizeof(search->owner));
  for (int y = 0; y < BOARD_SIZE; y++)
    for (int x = 0; x < BOARD_SIZE; x++)
      search->region[y][x] = board[y][x] != 0;

  search->region[row][column] = 1;
  if (find_articulation_points(search->region, row, column, search->articulation) < 0) {
    free(search);
    return -1;
  }
  RoomScore result = evaluate_room(search, row * BOARD_SIZE + column);
  free(search);
  return result.cells;
}

int isolated_survival_scores(const State *state, int scores[MAX_P]) {
  if (!state || !scores)
    return -1;

  for (int i = 0; i < MAX_P; i++)
    scores[i] = -1;

  int alive[MAX_P];
  int alive_count = 0;
  for (int player = 0; player < MAX_P; player++) {
    if (state->playern & (1u << player))
      alive[alive_count++] = player;
  }
  if (alive_count == 0)
    return 1;

  unsigned char owner_count[BOARD_SIZE][BOARD_SIZE];
  memset(owner_count, 0, sizeof(owner_count));
  int distances[BOARD_SIZE][BOARD_SIZE];

  for (int a = 0; a < alive_count; a++) {
    int player = alive[a];
    ui packed = state->players[player];
    int row = packed & 127, column = (packed >> 8) & 127;
    if (bfs_distances(state->board, row, column, distances) < 0)
      return -1;
    for (int y = 0; y < BOARD_SIZE; y++) {
      for (int x = 0; x < BOARD_SIZE; x++) {
        if (distances[y][x] == -1 || state->board[y][x])
          continue;
        if (owner_count[y][x] > 0)
          return 0;
        owner_count[y][x] = 1;
      }
    }
  }

  for (int a = 0; a < alive_count; a++) {
    int player = alive[a];
    ui packed = state->players[player];
    int row = packed & 127, column = (packed >> 8) & 127;
    int score = evaluate_isolated_chamber_fill(state->board, row, column);
    if (score < 0)
      score = evaluate_reachable_space(state->board, row, column);
    scores[player] = score < 0 ? 0 : score;
  }
  return 1;
}
