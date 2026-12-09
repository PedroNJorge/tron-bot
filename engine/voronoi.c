// Voronoi map of the board: every free cell belongs to the head that reaches it first.
#include <stdint.h>
#include <string.h>
#include <time.h>

#include "game.h"
#include "voronoi.h"

#define CELLS (128 * 128)

static const int DY[4] = {1, 0, -1, 0};
static const int DX[4] = {0, -1, 0, 1};

int voronoi_map(const State *state, uint8_t owner[CELLS], uint32_t neighbours[MAX_P]) {
  static uint16_t queue[CELLS + MAX_P], dist[CELLS];
  int head = 0, tail = 0;
  for (int cell = 0; cell < CELLS; cell++)
    owner[cell] = state->board[cell >> 7][cell & 127] ? VOR_WALL : VOR_FREE;
  for (int p = 0; p < MAX_P; p++) {
    if (!(state->playern & (1u << p)))
      continue;
    ui packed = state->players[p];
    int cell = (int)((packed & 127) * 128 + ((packed >> 8) & 127));
    owner[cell] = (uint8_t)p;
    dist[cell] = 0;
    queue[tail++] = (uint16_t)cell;
  }
  while (head < tail) {
    int cell = queue[head++];
    if (owner[cell] == VOR_TIE)
      continue; // contested cells do not spread
    int y = cell >> 7, x = cell & 127;
    for (int d = 0; d < 4; d++) {
      int next = (((y + DY[d]) & 127) << 7) | ((x + DX[d]) & 127);
      if (owner[next] == VOR_FREE) {
        owner[next] = owner[cell];
        dist[next] = (uint16_t)(dist[cell] + 1);
        queue[tail++] = (uint16_t)next;
      } else if (owner[next] < VOR_TIE && owner[next] != owner[cell] && dist[next] == dist[cell] + 1) {
        owner[next] = VOR_TIE;
      }
    }
  }
  int mine = 0;
  if (neighbours)
    memset(neighbours, 0, MAX_P * sizeof(uint32_t));
  for (int cell = 0; cell < CELLS; cell++) {
    int o = owner[cell];
    mine += o == 0;
    if (!neighbours || o >= VOR_TIE)
      continue;
    int y = cell >> 7, x = cell & 127;
    for (int d = 0; d < 4; d++) {
      int n = owner[(((y + DY[d]) & 127) << 7) | ((x + DX[d]) & 127)];
      if (n < VOR_TIE && n != o) {
        neighbours[o] |= 1u << n;
        neighbours[n] |= 1u << o;
      }
    }
  }
  if (neighbours) {
    // a tie line joins the riders on its two sides
    for (int cell = 0; cell < CELLS; cell++) {
      if (owner[cell] != VOR_TIE)
        continue;
      int y = cell >> 7, x = cell & 127, around[4], count = 0;
      for (int d = 0; d < 4; d++) {
        int n = owner[(((y + DY[d]) & 127) << 7) | ((x + DX[d]) & 127)];
        if (n < VOR_TIE)
          around[count++] = n;
      }
      for (int a = 0; a < count; a++)
        for (int b = 0; b < count; b++)
          if (around[a] != around[b])
            neighbours[around[a]] |= 1u << around[b];
    }
  }
  return mine;
}

double voronoi_time_us(const State *state, int repeats) {
  static uint8_t owner[CELLS];
  uint32_t neighbours[MAX_P];
  struct timespec a, b;
  clock_gettime(CLOCK_MONOTONIC, &a);
  int sink = 0;
  for (int i = 0; i < repeats; i++)
    sink += voronoi_map(state, owner, neighbours);
  clock_gettime(CLOCK_MONOTONIC, &b);
  double seconds = (double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec);
  return seconds * 1e6 / repeats + (sink < 0 ? 1.0 : 0.0);
}
