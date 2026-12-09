/*
 * Tests for the endgame filler (agents/minimax/fill.h).
 *  1. Small closed regions: the filler's move is optimal. Played out move by move it walks exactly the
 *     longest path found by an independent brute-force search.
 *  2. Any position: the move is legal when a legal move exists, the input is not modified.
 *  3. Time: a small budget is respected (up to one chamber evaluation of overshoot).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../agents/minimax/fill.h"
#include "test_util.h"

static const int DR[4] = {1, 0, -1, 0}, DC[4] = {0, -1, 0, 1}; /* south west north east */
static const int TURN[3] = {0, 3, 1};

/* independent reference: longest simple path from (r,c) over free cells, 4-neighbour moves */
static int longest(unsigned char b[128][128], int r, int c) {
  int best = 0;
  for (int d = 0; d < 4; d++) {
    int y = (r + DR[d]) & 127, x = (c + DC[d]) & 127;
    if (b[y][x])
      continue;
    b[y][x] = 1;
    int v = 1 + longest(b, y, x);
    b[y][x] = 0;
    if (v > best)
      best = v;
  }
  return best;
}

static int step(State *s, int mv) {
  const unsigned p = s->players[0];
  const int dir = (int)(((p >> 16) & 3) + TURN[mv]) & 3;
  const int nr = (int)((p & 127) + DR[dir]) & 127, nc = (int)(((p >> 8) & 127) + DC[dir]) & 127;
  if (s->board[nr][nc])
    return 0;
  s->board[nr][nc] = 1;
  s->players[0] = (unsigned)nr | ((unsigned)nc << 8) | ((unsigned)dir << 16);
  return 1;
}

static void test_exact(void) {
  static State s;
  int cases = 0, nonempty = 0, total = 0;
  for (int t = 0; t < 80; t++) {
    memset(&s, 0, sizeof s);
    memset(s.board, 1, sizeof s.board); /* everything is wall ... */
    const int h = 3 + (int)(rnd() % 3), w = 3 + (int)(rnd() % 4); /* ... except a small pocket */
    const int r0 = (int)(rnd() % 128), c0 = (int)(rnd() % 128);
    int free_cells = 0;
    for (int i = 0; i < h; i++)
      for (int j = 0; j < w; j++)
        if (rnd() % 100 < 82) {
          s.board[(r0 + i) & 127][(c0 + j) & 127] = 0;
          free_cells++;
        }
    /* our head: a wall cell next to the pocket, so it can enter */
    const int hr = (r0 - 1) & 127, hc = (c0 + (int)(rnd() % w)) & 127;
    s.board[hr][hc] = 1;
    s.players[0] = (unsigned)hr | ((unsigned)hc << 8) | (0u << 16); /* heading south, into the pocket */
    s.playern = 1;

    static unsigned char copy[128][128];
    memcpy(copy, s.board, sizeof copy);
    const int expect = longest(copy, hr, hc);
    /* the first move must go south (heading) or turn: moves are relative, the reference allows any direction but
       the reversal is a wall anyway, so the optimum is the same */
    int walked = 0;
    State play = s;
    for (int i = 0; i < 200; i++) {
      FillResult r;
      fill_choose(&play, 1000, 60, &r);
      if (free_cells <= 14) /* bigger pockets have too many paths to finish exhaustively within the time */
        CHECK(r.exact || r.move == 0, "case %d step %d: not exact in a tiny region", t, i);
      if (!step(&play, r.move))
        break;
      walked++;
    }
    CHECK(walked == expect, "case %d (%d free cells): filler walked %d, longest path is %d", t, free_cells, walked, expect);
    cases++;
    nonempty += expect > 0;
    total += expect;
  }
  printf("closed pockets: %d cases (%d with a walkable path, %d steps in all): filler = brute-force longest path\n", cases, nonempty,
         total);
}

static void test_any(void) {
  static State s, before;
  int checked = 0;
  for (int t = 0; t < 150; t++) {
    int n;
    random_state(&s, &n, 10 + (int)(rnd() % 50), (t % 2) ? 128 : 12);
    if (!(s.playern & 1u))
      continue;
    before = s;
    FillResult r;
    fill_choose(&s, 3, 60, &r);
    CHECK(memcmp(&s, &before, sizeof s) == 0, "case %d: the input state was modified", t);
    CHECK(r.move >= 0 && r.move <= 2, "case %d: move %d out of range", t, r.move);
    const unsigned p = s.players[0];
    int legal[3], any = 0;
    for (int mv = 0; mv < 3; mv++) {
      const int dir = (int)(((p >> 16) & 3) + TURN[mv]) & 3;
      legal[mv] = !s.board[(int)((p & 127) + DR[dir]) & 127][(int)(((p >> 8) & 127) + DC[dir]) & 127];
      any |= legal[mv];
    }
    CHECK(!any || legal[r.move], "case %d: chose the blocked move %d", t, r.move);
    checked++;
  }
  printf("random positions: %d moves legal, input untouched\n", checked);
}

static void test_time(void) {
  static State s;
  double worst = 0;
  structured_state(&s, 400);
  s.playern = 1;
  for (int budget = 2; budget <= 30; budget += 4) {
    const double t0 = now();
    FillResult r;
    fill_choose(&s, budget, 60, &r);
    const double ms = (now() - t0) * 1e3;
    if (ms - budget > worst)
      worst = ms - budget;
    CHECK(ms < budget + 25, "budget %d ms took %.1f ms", budget, ms);
  }
  printf("time: budgets 2..30 ms respected, worst overshoot %.1f ms (one chamber evaluation)\n", worst);
}

int main(void) {
  test_exact();
  test_any();
  test_time();
  if (failures) {
    printf("FAILED: %d mismatches\n", failures);
    return 1;
  }
  printf("OK: the filler is optimal in closed pockets, always legal and on time.\n");
  return 0;
}