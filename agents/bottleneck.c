#include "bottleneck.h"
#include "../engine/utils.h"
#include <stdlib.h>

#define CELLS (BOARD_SIZE * BOARD_SIZE)
#define HORIZON 6

static int cell_of(ui head) {
  return (head & 127) * BOARD_SIZE + ((head >> 8) & 127);
}

static int step_cell(int cell, int heading) {
  ui y, x;
  move_xy(cell / BOARD_SIZE, cell % BOARD_SIZE, heading, &y, &x);
  return y * BOARD_SIZE + x;
}

static int destination(ui head, int move) {
  const int turns[3] = {0, -1, 1};
  return step_cell(cell_of(head), ((head >> 16) + turns[move] + 4) & 3);
}

static int occupied(const State *state, int cell) {
  return state->board[cell / BOARD_SIZE][cell % BOARD_SIZE] != 0;
}

static void advance_own(State *state, int move) {
  const int turns[3] = {0, -1, 1};
  int cell = destination(state->players[0], move);
  int heading = ((state->players[0] >> 16) + turns[move] + 4) & 3;
  state->players[0] = cell / BOARD_SIZE | ((cell % BOARD_SIZE) << 8) | (heading << 16);
  state->board[cell / BOARD_SIZE][cell % BOARD_SIZE] = 1;
}

static int distance(int a, int b) {
  int dy = abs(a / BOARD_SIZE - b / BOARD_SIZE);
  int dx = abs(a % BOARD_SIZE - b % BOARD_SIZE);
  return (dy < 64 ? dy : 128 - dy) + (dx < 64 ? dx : 128 - dx);
}

// A local filter only. Flood fills below verify that removal really splits space.
static int possible_gate(const State *state, int cell) {
  const int dy[8] = {-1, -1, 0, 1, 1, 1, 0, -1};
  const int dx[8] = {0, 1, 1, 1, 0, -1, -1, -1};
  int open[8], groups = 0;
  for (int i = 0; i < 8; ++i)
    open[i] = !state->board[(cell / BOARD_SIZE + dy[i]) & 127]
                          [(cell % BOARD_SIZE + dx[i]) & 127];
  for (int i = 0; i < 8; i += 2)
    groups += open[i] && !(open[(i + 7) & 7] && open[(i + 6) & 7]);
  return groups >= 2;
}

static int reachable(const State *state, int player) {
  int distances[BOARD_SIZE][BOARD_SIZE];
  ui head = state->players[player];
  return bfs_distances(state->board, head & 127, (head >> 8) & 127, distances);
}

static int territory(const State *state) {
  int positions[MAX_P][2], count = 0;
  int owner[BOARD_SIZE][BOARD_SIZE], cells = 0;
  for (int p = 0; p < MAX_P; ++p) {
    if (!(state->playern & (1u << p)))
      continue;
    positions[count][0] = state->players[p] & 127;
    positions[count++][1] = (state->players[p] >> 8) & 127;
  }
  if (voronoi(state->board, positions, count, owner) != 0)
    return 0;
  for (int y = 0; y < BOARD_SIZE; ++y)
    for (int x = 0; x < BOARD_SIZE; ++x)
      cells += owner[y][x] == 0;
  return cells;
}

int choose_bottleneck_move(const State *state, int base_move) {
  if (!state || !(state->playern & 1u) || base_move < 0 || base_move > 2)
    return base_move;
  unsigned legal = 0, near = 0;
  for (int a = 0; a < 3; ++a)
    if (!occupied(state, destination(state->players[0], a)))
      legal |= 1u << a;
  if (!(legal & (1u << base_move)) || !(legal & (legal - 1)))
    return base_move;

  int origin = cell_of(state->players[0]);
  for (int p = 1; p < MAX_P; ++p)
    if ((state->playern & (1u << p)) &&
        distance(origin, cell_of(state->players[p])) <= 24)
      near |= 1u << p;
  if (!near)
    return base_move;

  // Static shortest arrivals are optimistic for rivals, including their first turn.
  // Our route must beat every rival at every cell, not merely at the doorway.
  unsigned char rival[CELLS], dist[CELLS] = {0}, heading[CELLS];
  unsigned short parent[CELLS], queue[CELLS];
  for (int cell = 0; cell < CELLS; ++cell)
    rival[cell] = HORIZON + 2;
  int front = 0, back = 0;
  for (int p = 1; p < MAX_P; ++p) {
    if (!(state->playern & (1u << p)))
      continue;
    int cell = cell_of(state->players[p]);
    if (rival[cell] == 0)
      continue;
    rival[cell] = 0;
    queue[back++] = cell;
  }
  while (front < back) {
    int cell = queue[front++];
    if (rival[cell] > HORIZON)
      continue;
    for (int dir = 0; dir < 4; ++dir) {
      int next = step_cell(cell, dir);
      if (occupied(state, next) || rival[next] <= HORIZON + 1)
        continue;
      rival[next] = rival[cell] + 1;
      queue[back++] = next;
    }
  }

  // At most 84 other cells lie within six toroidal Manhattan steps of the head.
  int gates[84], gate_count = 0;
  front = 0;
  back = 0;
  queue[back++] = origin;
  heading[origin] = state->players[0] >> 16;
  dist[origin] = 1;
  while (front < back) {
    int cell = queue[front++], step = dist[cell];
    if (step > HORIZON)
      continue;
    for (int turn = -1; turn <= 1; ++turn) {
      int dir = (heading[cell] + turn + 4) & 3;
      int next = step_cell(cell, dir);
      if (occupied(state, next) || dist[next] || rival[next] <= step)
        continue;
      dist[next] = step + 1;
      heading[next] = dir;
      parent[next] = cell;
      queue[back++] = next;
      if (possible_gate(state, next))
        gates[gate_count++] = next;
    }
  }

  int opponent_area[MAX_P] = {0};
  int reference = -1, best = 0, winner = base_move;
  for (int i = 0; i < gate_count; ++i) {
    int gate = gates[i], steps = dist[gate] - 1, denied = 0;
    State closed = *state;
    closed.board[gate / BOARD_SIZE][gate % BOARD_SIZE] = 1;
    for (int p = 1; p < MAX_P; ++p) {
      if (!(near & (1u << p)) || distance(cell_of(state->players[p]), gate) > 18)
        continue;
      if (!opponent_area[p])
        opponent_area[p] = reachable(state, p);
      if (opponent_area[p] < 128)
        continue;
      int left = reachable(&closed, p), loss = opponent_area[p] - left;
      if (loss >= 128 && 2 * left <= opponent_area[p] && loss > denied)
        denied = loss;
    }
    if (!denied)
      continue;

    int moves[HORIZON], cell = gate;
    for (int k = steps - 1; k >= 0; --k) {
      int prev = parent[cell], turn = (heading[cell] + 4 - heading[prev]) & 3;
      moves[k] = turn == 3 ? 1 : turn == 1 ? 2 : 0;
      cell = prev;
    }
    State after = *state;
    for (int k = 0; k < steps; ++k)
      advance_own(&after, moves[k]);
    int escape = 0;
    for (int a = 0; a < 3; ++a) {
      int next = destination(after.players[0], a);
      if (!occupied(&after, next) && rival[next] > steps + 1)
        escape = 1;
    }
    if (!escape || reachable(&after, 0) < 256)
      continue;
    if (reference < 0) {
      State normal = *state;
      advance_own(&normal, base_move);
      reference = territory(&normal);
    }
    State first = *state;
    advance_own(&first, moves[0]);
    if (100 * territory(&first) < 95 * reference)
      continue;

    // Prefer larger cuts and shorter routes. Recompute the route next turn.
    int score = (denied < 1024 ? denied : 1024) - 32 * steps;
    if (score > best) {
      best = score;
      winner = moves[0];
    }
  }
  return winner;
}
