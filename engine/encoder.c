/*
 * The 16 global features:
 *   0-3   forward: is free | reachable cells / free cells |
 *                  our territory / free cells | an opponent can enter it
 *   4-7   left:    the same four
 *   8-11  right:   the same four
 *   12    living opponents / 15
 *   13    fraction of the board that is occupied
 *   14    nearest opponent, cells ahead (negative = behind) / 64
 *   15    nearest opponent, cells to the right (negative = left) / 64
 */
#include "encoder.h"

#include <stdlib.h>
#include <string.h>

#define CELLS (128 * 128)
#define TIE 255

static const int DY[4] = {1, 0, -1, 0}; // south, west, north, east
static const int DX[4] = {0, -1, 0, 1};
static const int TURN[3] = {0, 3, 1};   // forward, left, right

void tron_view(const State *state, int player, State *view) {
  *view = *state;
  view->players[0] = state->players[player];
  view->players[player] = state->players[0];
  unsigned first = state->playern & 1u, other = (state->playern >> player) & 1u;
  view->playern &= ~(1u | (1u << player));
  view->playern |= other | (first << player);
}

static void neighbours(int cell, int out[4]) {
  int row = cell >> 7, column = cell & 127;
  out[0] = (((row + 1) & 127) << 7) | column;
  out[1] = (row << 7) | ((column - 1) & 127);
  out[2] = (((row - 1) & 127) << 7) | column;
  out[3] = (row << 7) | ((column + 1) & 127);
}

// Free cells connected to the free cell `start`, including it.
static int flood_fill(const uc *board, int start) {
  static uint8_t seen[CELLS];
  static uint16_t queue[CELLS];
  memset(seen, 0, sizeof seen);
  int head = 0, tail = 0, next[4];
  queue[tail++] = (uint16_t)start;
  seen[start] = 1;
  while (head < tail) {
    neighbours(queue[head++], next);
    for (int d = 0; d < 4; d++)
      if (!board[next[d]] && !seen[next[d]]) {
        seen[next[d]] = 1;
        queue[tail++] = (uint16_t)next[d];
      }
  }
  return tail;
}

/* Free cells that source 0 reaches strictly before every other source, found
 * with one multi-source BFS. blocked is one extra occupied cell (our target). */
static int territory(const uc *board, const int *source, int sources) {
  static uint16_t level[CELLS], queue[CELLS + MAX_P];
  static uint8_t owner[CELLS];
  memset(level, 0, sizeof level);
  int head = 0, tail = 0, mine = 0, next[4];
  for (int i = 0; i < sources; i++) {
    level[source[i]] = 1;
    owner[source[i]] = (uint8_t)i;
    queue[tail++] = (uint16_t)source[i];
  }
  while (head < tail) {
    int cell = queue[head++];
    uint8_t who = owner[cell];
    uint16_t depth = (uint16_t)(level[cell] + 1);
    if (level[cell] > 1 && who == 0)
      mine++;
    neighbours(cell, next);
    for (int d = 0; d < 4; d++) {
      int n = next[d];
      if (board[n] || n == source[0])
        continue;
      if (!level[n]) {
        level[n] = depth;
        owner[n] = who;
        queue[tail++] = (uint16_t)n;
      } else if (level[n] == depth && owner[n] != who) {
        owner[n] = TIE;
      }
    }
  }
  return mine;
}

// Shortest signed difference on the torus, in [-64, 63].
static int wrap(int d) { return ((d + 64) & 127) - 64; }

void tron_encode(const State *state, uint8_t occupied[ENC_BITS], int16_t heads[ENC_HEADS],
                 float features[ENC_FEATURES]) {
  const uc *board = &state->board[0][0];
  int row = state->players[0] & 127, column = (state->players[0] >> 8) & 127;
  int heading = (state->players[0] >> 16) & 3, right = (heading + 1) & 3;

  memset(occupied, 0, ENC_BITS);
  int free_cells = 0;
  for (int y = 0; y < 128; y++)
    for (int x = 0; x < 128; x++) {
      int sy = (row - (y - 64) * DY[heading] + (x - 64) * DY[right]) & 127;
      int sx = (column - (y - 64) * DX[heading] + (x - 64) * DX[right]) & 127;
      if (state->board[sy][sx]) {
        int i = y * 128 + x;
        occupied[i >> 3] |= (uint8_t)(0x80 >> (i & 7));
      } else {
        free_cells++;
      }
    }

  int opponent[MAX_P], opponents = 0;
  int nearest = 1 << 20, ahead = 0, side = 0;
  for (int i = 0; i < ENC_HEADS; i++)
    heads[i] = -1;
  for (int p = 1; p < MAX_P; p++) {
    if (!(state->playern & (1u << p)))
      continue;
    int py = state->players[p] & 127, px = (state->players[p] >> 8) & 127;
    int dr = wrap(py - row), dc = wrap(px - column);
    int a = dr * DY[heading] + dc * DX[heading];
    int r = dr * DY[right] + dc * DX[right];
    heads[opponents] = (int16_t)((((64 - a) & 127) << 7) | ((64 + r) & 127));
    opponent[opponents++] = (py << 7) | px;
    if (abs(dr) + abs(dc) < nearest) {
      nearest = abs(dr) + abs(dc);
      ahead = a;
      side = r;
    }
  }

  memset(features, 0, ENC_FEATURES * sizeof *features);
  float scale = free_cells ? 1.0f / (float)free_cells : 0.0f;
  for (int move = 0; move < 3; move++) {
    int direction = (heading + TURN[move]) & 3;
    int target = (((row + DY[direction]) & 127) << 7) | ((column + DX[direction]) & 127);
    if (board[target])
      continue;
    float *f = features + 4 * move;
    f[0] = 1.0f;
    f[1] = (float)flood_fill(board, target) * scale;

    int source[MAX_P];
    source[0] = target;
    memcpy(source + 1, opponent, (size_t)opponents * sizeof *opponent);
    f[2] = (float)territory(board, source, opponents + 1) * scale;

    int next[4];
    neighbours(target, next);
    for (int i = 0; i < opponents; i++)
      for (int d = 0; d < 4; d++)
        if (next[d] == opponent[i])
          f[3] = 1.0f;
  }
  features[12] = (float)(opponents > 15 ? 15 : opponents) / 15.0f;
  features[13] = 1.0f - (float)free_cells / (float)CELLS;
  features[14] = (float)ahead / 64.0f;
  features[15] = (float)side / 64.0f;
}
