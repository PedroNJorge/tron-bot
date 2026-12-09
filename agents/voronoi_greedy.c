// Voronoi greedy bot: pick the move that leaves us the largest expected Voronoi area.
//
// Priority list, in order:
//   0 legal moves only (a single legal move is played at once)
//   1 closed pocket (our Voronoi region touches nobody's): hand over to the chambers filler
//   2 safety: drop moves another head can enter next turn, and moves into a region smaller than
//     half of our Voronoi area (if that leaves nothing, relax in that order)
//   3 score every remaining move by the expected area after the neighbours' replies. A neighbour
//     is a rider whose Voronoi region touches ours. Replies follow a fixed prior (forward 3.5,
//     left 1, right 1 over its free moves). With at most JOINT_MAX_N neighbours, every
//     combination of replies is evaluated (exact expectation); with more, each neighbour deviates
//     alone from its most likely reply (first-order expectation). Riders that do not touch us go
//     on with their most likely reply.
#include <stdint.h>
#include <string.h>
#include <time.h>

#include "chambers_edges_parity.h"
#include "../engine/game.h"
#include "../engine/voronoi.h"
#include "voronoi_greedy.h"

#define CELLS (128 * 128)
#define JOINT_MAX_N 5
#define DEADLINE_MS 900.0
#define POCKET_MIN 40
#define POCKET_MAX 2000

static const int DY[4] = {1, 0, -1, 0}; // south, west, north, east
static const int DX[4] = {0, -1, 0, 1};
static const int TURN[3] = {0, 3, 1};   // forward, left, right
static const double WEIGHT[3] = {3.5, 1.0, 1.0};

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec * 1e3 + (double)t.tv_nsec * 1e-6;
}

static int step_cell(ui packed, int move, int *new_dir) {
  int row = (int)(packed & 127), column = (int)((packed >> 8) & 127), dir = (int)((packed >> 16) & 3);
  int nd = (dir + TURN[move]) & 3;
  *new_dir = nd;
  return (((row + DY[nd]) & 127) << 7) | ((column + DX[nd]) & 127);
}

static int occupied(const State *state, int cell) { return state->board[cell >> 7][cell & 127] != 0; }

// At least `need` free cells connected to `start` (counting it).
static int region_at_least(const State *state, int start, int need) {
  static uint16_t queue[CELLS];
  static uint32_t stamp[CELLS], generation = 0;
  if (++generation == 0) {
    memset(stamp, 0, sizeof stamp);
    generation = 1;
  }
  int head = 0, tail = 0;
  queue[tail++] = (uint16_t)start;
  stamp[start] = generation;
  while (head < tail && tail < need) {
    int cell = queue[head++], y = cell >> 7, x = cell & 127;
    for (int d = 0; d < 4; d++) {
      int next = (((y + DY[d]) & 127) << 7) | ((x + DX[d]) & 127);
      if (stamp[next] != generation && !occupied(state, next)) {
        stamp[next] = generation;
        queue[tail++] = (uint16_t)next;
      }
    }
  }
  return tail >= need;
}

// Our Voronoi area after we play `my_move` and every opponent p plays reply[p] (-1: it crashes).
static int area_after(const State *base, int my_move, const int reply[MAX_P]) {
  static uint8_t owner[CELLS];
  State tmp = *base;
  int landing[MAX_P], who[MAX_P], dirs[MAX_P], n = 0;
  for (int p = 0; p < MAX_P; p++) {
    if (!(base->playern & (1u << p)))
      continue;
    int move = p == 0 ? my_move : reply[p];
    if (move < 0) {
      tmp.playern &= ~(1u << p);
      continue;
    }
    int nd, cell = step_cell(base->players[p], move, &nd);
    if (occupied(base, cell)) {
      tmp.playern &= ~(1u << p);
      continue;
    }
    landing[n] = cell, who[n] = p, dirs[n] = nd, n++;
  }
  for (int i = 0; i < n; i++) {
    int clash = 0;
    for (int j = 0; j < n; j++)
      clash |= j != i && landing[j] == landing[i];
    if (clash)
      tmp.playern &= ~(1u << who[i]); // two riders in one cell: both crash
  }
  for (int i = 0; i < n; i++)
    if (tmp.playern & (1u << who[i])) {
      int cell = landing[i];
      tmp.board[cell >> 7][cell & 127] = 1;
      tmp.players[who[i]] = (ui)((cell >> 7) | ((cell & 127) << 8) | (dirs[i] << 16));
    }
  if (!(tmp.playern & 1u))
    return 0;
  return voronoi_map(&tmp, owner, NULL);
}

int choose_voronoi_greedy_move(State *state) {
  double start = now_ms();
  int cell[3], legal[3] = {0, 0, 0}, count = 0, last = 0;
  for (int m = 0; m < 3; m++) {
    int nd;
    cell[m] = step_cell(state->players[0], m, &nd);
    legal[m] = !occupied(state, cell[m]);
    count += legal[m];
    if (legal[m])
      last = m;
  }
  if (count == 0)
    return 0;
  if (count == 1)
    return last;

  static uint8_t owner[CELLS];
  uint32_t near[MAX_P];
  int area = voronoi_map(state, owner, near);
  if (near[0] == 0)
    return choose_chambers_edges_parity_move(state); // closed pocket: fill

  // safety
  int reach[3 * MAX_P], reaches = 0;
  for (int p = 1; p < MAX_P; p++)
    if (state->playern & (1u << p))
      for (int m = 0; m < 3; m++) {
        int nd;
        reach[reaches++] = step_cell(state->players[p], m, &nd);
      }
  int need = area / 2 < POCKET_MIN ? POCKET_MIN : (area / 2 > POCKET_MAX ? POCKET_MAX : area / 2);
  int roomy[3], calm[3], safe[3];
  for (int m = 0; m < 3; m++) {
    roomy[m] = legal[m] && region_at_least(state, cell[m], need);
    calm[m] = legal[m];
    for (int k = 0; k < reaches; k++)
      if (reach[k] == cell[m])
        calm[m] = 0;
  }
  int any = 0;
  for (int pass = 0; pass < 4 && !any; pass++)
    for (int m = 0; m < 3; m++) {
      safe[m] = pass == 0 ? roomy[m] && calm[m] : pass == 1 ? roomy[m] : pass == 2 ? calm[m] : legal[m];
      any |= safe[m];
    }
  int moves = 0, only = 0;
  for (int m = 0; m < 3; m++)
    if (safe[m])
      moves++, only = m;
  if (moves == 1)
    return only;

  // opponents: free moves ordered by prior probability, base reply = the most likely one
  int base[MAX_P], branch[MAX_P], branches = 0;
  int options[MAX_P][3], option_count[MAX_P];
  double prob[MAX_P][3];
  int neighbours = 0;
  for (int p = 1; p < MAX_P; p++) {
    base[p] = -1;
    if (!(state->playern & (1u << p)))
      continue;
    int free_move[3], total = 0;
    double sum = 0.0;
    for (int m = 0; m < 3; m++) {
      int nd;
      free_move[m] = !occupied(state, step_cell(state->players[p], m, &nd));
      if (free_move[m])
        total++, sum += WEIGHT[m];
    }
    option_count[p] = 0;
    for (int m = 0; m < 3; m++)
      if (free_move[m]) {
        options[p][option_count[p]] = m;
        prob[p][option_count[p]++] = WEIGHT[m] / sum;
      }
    if (total)
      base[p] = options[p][0]; // forward first, then left, then right: the weights are ordered
    if (near[0] >> p & 1)
      neighbours++;
    if ((near[0] >> p & 1) && total >= 2)
      branch[branches++] = p;
  }

  double score[3] = {0.0, 0.0, 0.0};
  int reply[MAX_P];
  memcpy(reply, base, sizeof reply);
  if (neighbours <= JOINT_MAX_N) {
    int index[MAX_P];
    memset(index, 0, sizeof index);
    double mass = 0.0;
    for (;;) {
      double p_profile = 1.0;
      for (int b = 0; b < branches; b++) {
        int p = branch[b];
        reply[p] = options[p][index[b]];
        p_profile *= prob[p][index[b]];
      }
      for (int m = 0; m < 3; m++)
        if (safe[m])
          score[m] += p_profile * area_after(state, m, reply);
      mass += p_profile;
      int b = 0;
      while (b < branches && ++index[b] == option_count[branch[b]])
        index[b++] = 0;
      if (b == branches || now_ms() - start > DEADLINE_MS)
        break;
    }
    for (int m = 0; m < 3; m++)
      score[m] /= mass;
  } else {
    double reference[3] = {0.0, 0.0, 0.0};
    for (int m = 0; m < 3; m++)
      if (safe[m])
        reference[m] = score[m] = area_after(state, m, reply);
    for (int b = 0; b < branches && now_ms() - start < DEADLINE_MS; b++) {
      int p = branch[b];
      for (int o = 1; o < option_count[p]; o++) {
        reply[p] = options[p][o];
        for (int m = 0; m < 3; m++)
          if (safe[m])
            score[m] += prob[p][o] * (area_after(state, m, reply) - reference[m]);
      }
      reply[p] = base[p];
    }
  }
  int best = -1;
  for (int m = 0; m < 3; m++)
    if (safe[m] && (best < 0 || score[m] > score[best]))
      best = m;
  return best;
}

// 1 when no rider's Voronoi region touches ours (a closed pocket: nothing left to fight for).
int voronoi_closed_pocket(State *state) {
  static uint8_t owner[CELLS];
  uint32_t near[MAX_P];
  voronoi_map(state, owner, near);
  return near[0] == 0;
}

// The chambers filler for such a pocket (same as the greedy bot's pocket branch).
int voronoi_fill_move(State *state) { return choose_chambers_edges_parity_move(state); }
