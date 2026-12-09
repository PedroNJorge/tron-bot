#include "chambers_edges_parity.h"
#include "../engine/evaluation.h"
#include <stdlib.h>

#define CELLS (BOARD_SIZE * BOARD_SIZE)

typedef struct {
  int cells, edges, front;
} Score;

typedef struct {
  int black, white, edges, front;
} Room;

// Same chamber traversal as territory_chambers, kept separate from that agent.
typedef struct {
  const unsigned char (*board)[BOARD_SIZE];
  unsigned char region[BOARD_SIZE][BOARD_SIZE];
  unsigned char articulation[BOARD_SIZE][BOARD_SIZE];
  unsigned char visited[BOARD_SIZE][BOARD_SIZE];
  int queue[CELLS], distance[CELLS];
  int exits[4 * CELLS], exit_distance[4 * CELLS], exit_edges[4 * CELLS];
  int exit_count;
} Search;

// Explore one room, stopping at its articulation-point doorways.
static Room explore_room(Search *search, int start) {
  Room room = {0};
  int head = 0, tail = 0;
  search->queue[tail++] = start;
  search->visited[start / BOARD_SIZE][start % BOARD_SIZE] = 1;
  search->distance[start] = 0;

  while (head < tail) {
    int cell = search->queue[head++];
    int row = cell / BOARD_SIZE, column = cell % BOARD_SIZE;
    if (!search->board[row][column]) {
      if ((row + column) & 1)
        room.white++;
      else
        room.black++;
    }

    for (int direction = 0; direction < 4; direction++) {
      ui y, x;
      move_xy(row, column, direction, &y, &x);
      if (search->board[y][x])
        continue;
      if (search->region[y][x]) {
        room.front = 1;
        continue;
      }
      // Each free-to-free connection is counted twice.
      if (!search->board[row][column] && !search->articulation[row][column] &&
          !search->articulation[y][x])
        room.edges++;
      if (search->visited[y][x])
        continue;

      int neighbor = y * BOARD_SIZE + x;
      if (search->articulation[row][column] || search->articulation[y][x]) {
        int exit = search->exit_count++;
        search->exits[exit] = neighbor;
        search->exit_distance[exit] = search->distance[cell] + 1;
        search->exit_edges[exit] = search->board[row][column] ? 0 : 2;
      } else {
        search->visited[y][x] = 1;
        search->distance[neighbor] = search->distance[cell] + 1;
        search->queue[tail++] = neighbor;
      }
    }
  }
  return room;
}

// A path alternates black and white cells. Its entrance and exit fix the limit.
static int room_limit(Search *search, Room room, int start, int exit) {
  int row = start / BOARD_SIZE, column = start % BOARD_SIZE;
  int color = (row + column) & 1;
  int occupied = search->board[row][column] != 0;
  int same = (color ? room.white : room.black) + occupied;
  int opposite = color ? room.black : room.white;
  int limit;
  if (exit >= 0 && ((exit / BOARD_SIZE + exit % BOARD_SIZE) & 1) == color) {
    limit = 2 * (same < opposite ? same : opposite);
  } else {
    int end_limit = 2 * same - (exit >= 0);
    limit = 2 * opposite + 1 < end_limit ? 2 * opposite + 1 : end_limit;
  }
  return limit > occupied ? limit - occupied : 0;
}

static Score evaluate_room(Search *search, int start) {
  int first_exit = search->exit_count;
  Room room = explore_room(search, start);
  int last_exit = search->exit_count;
  Score best = {-1, 0, room.front};

  for (int i = first_exit; i < last_exit; i++) {
    int exit = search->exits[i];
    if (search->visited[exit / BOARD_SIZE][exit % BOARD_SIZE])
      continue;

    Score child = evaluate_room(search, exit);
    int crossing = search->exit_distance[i] - 1;
    crossing += search->board[start / BOARD_SIZE][start % BOARD_SIZE] == 0;
    // Preserve the original agent's crossing-only estimate towards a battlefront.
    int cells = child.cells + (child.front ? crossing : room_limit(search, room, start, exit));
    int edges = child.edges + (child.front ? 2 * crossing : room.edges + search->exit_edges[i]);
    if (cells > best.cells || (cells == best.cells && edges > best.edges))
      best = (Score){cells, edges, room.front || child.front};
  }
  if (best.cells < 0)
    best = (Score){room_limit(search, room, start, -1), room.edges, room.front};
  return best;
}

static Score score_chambers(const unsigned char board[BOARD_SIZE][BOARD_SIZE],
                             const int positions[][2], int player_count) {
  Score invalid = {-1, 0, 0};
  int owner[BOARD_SIZE][BOARD_SIZE];
  if (voronoi(board, positions, player_count, owner) != 0)
    return invalid;
  Search *search = calloc(1, sizeof(*search));
  if (!search)
    return invalid;
  search->board = board;
  for (int y = 0; y < BOARD_SIZE; y++)
    for (int x = 0; x < BOARD_SIZE; x++)
      search->region[y][x] = owner[y][x] != 0;

  int row = positions[0][0], column = positions[0][1];
  search->region[row][column] = 1;
  if (find_articulation_points(search->region, row, column, search->articulation) < 0) {
    free(search);
    return invalid;
  }
  Score result = evaluate_room(search, row * BOARD_SIZE + column);
  free(search);
  return result;
}

int choose_chambers_edges_parity_move(const State *state) {
  if (!state || !(state->playern & 1u))
    return 0;

  int positions[MAX_P][2], player_count = 0;
  for (int player = 0; player < MAX_P; player++) {
    if (!(state->playern & (1u << player)))
      continue;
    positions[player_count][0] = state->players[player] & 127;
    positions[player_count++][1] = (state->players[player] >> 8) & 127;
  }
  ui row = state->players[0] & 127, column = (state->players[0] >> 8) & 127;
  int heading = (state->players[0] >> 16) & 3;
  const int turns[3] = {0, -1, 1};
  int best_move = 0, best_risk = 2, best_cells = -1, best_edges = -1;

  for (int move = 0; move < 3; move++) {
    int direction = (heading + turns[move] + 4) & 3;
    ui y, x;
    move_xy(row, column, direction, &y, &x);
    if (state->board[y][x])
      continue;
    int risk = opponent_can_reach(state, y, x);
    if (risk > best_risk)
      continue;

    State next = *state;
    next.board[y][x] = 1;
    positions[0][0] = y;
    positions[0][1] = x;
    Score score = score_chambers(next.board, positions, player_count);
    if (score.cells < 0)
      score.cells = evaluate_reachable_space(next.board, y, x);
    if (risk < best_risk || (risk == best_risk &&
        (score.cells > best_cells || (score.cells == best_cells && score.edges > best_edges)))) {
      best_move = move;
      best_risk = risk;
      best_cells = score.cells;
      best_edges = score.edges;
    }
  }
  return best_move;
}

// Score of the position as it stands (our head already on the board): parity-adjusted chamber
// cells we can still fill, and the free-edge tie-break through *edges (may be NULL).
// Used by the minimax agent's endgame filler (agents/minimax/fill.h).
int chambers_edges_parity_score(const State *state, int *edges) {
  int positions[MAX_P][2], player_count = 0;
  for (int player = 0; player < MAX_P; player++) {
    if (!(state->playern & (1u << player)))
      continue;
    positions[player_count][0] = state->players[player] & 127;
    positions[player_count++][1] = (state->players[player] >> 8) & 127;
  }
  Score score = score_chambers(state->board, positions, player_count);
  if (score.cells < 0) {
    score.cells = evaluate_reachable_space(state->board, positions[0][0], positions[0][1]);
    score.edges = 0;
  }
  if (edges)
    *edges = score.edges;
  return score.cells;
}