/*
 * Tests for agents/minimax/eval_core.h against the engine's own implementations
 * (engine/utils.c voronoi(), bfs_distances(), engine/evaluation.c):
 *   - per-cell Voronoi ownership, rider territories and tied cells are identical
 *     (the engine runs one BFS per rider, the core one fused BFS);
 *   - the level cap counts exactly the cells within that many steps;
 *   - reach (flood fill) and path distances to opponents match;
 *   - repeated calls (generation tags, no clearing), dead riders, tag wrap-around.
 *   ./tests/test_eval          run the tests
 *   ./tests/test_eval --bench  also print the cost per evaluation
 * Build and run with:  make test
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../agents/minimax/eval_core.h"
#include "../engine/evaluation.h"
#include "test_util.h"

/* Compare the core with the engine on one position. */
static void compare(const State *s, int n, int max_level, const char *tag) {
  static Model m;
  static EvalOut out;
  static int owner[128][128];
  static int dist[MAX_P][128][128];

  model_init(&m, s);

  int rider_of[MAX_P], count = 0, pos[MAX_P][2];
  for (int i = 0; i < n; i++) {
    if (!m.alive[i])
      continue;
    rider_of[count] = i;
    pos[count][0] = m.row[i];
    pos[count][1] = m.col[i];
    count++;
  }

  /* Territory pass first; snapshot who owns each cell before the reach pass reuses the marks. */
  static int got[EVAL_CELLS];
  eval_territory(&m, max_level, &out);
  for (int cell = 0; cell < EVAL_CELLS; cell++)
    got[cell] = eval_cell_owner(cell);
  eval_reach(&m, &out);

  /* Reference ownership: min distance and owners per free cell, from one BFS per rider. */
  for (int k = 0; k < count; k++)
    bfs_distances(m.board, pos[k][0], pos[k][1], dist[k]);
  int ref_terr[MAX_P] = {0}, ref_tied = 0, bad_cells = 0, ref_near = 0;
  for (int r = 0; r < 128; r++)
    for (int c = 0; c < 128; c++) {
      if (m.board[r][c])
        continue;
      int best = -1, who = -1, ties = 0;
      for (int k = 0; k < count; k++) {
        int d = dist[k][r][c];
        if (d < 0)
          continue;
        if (best < 0 || d < best) {
          best = d;
          who = k;
          ties = 0;
        } else if (d == best) {
          ties++;
        }
      }
      int expected; /* what the core should say about this cell */
      if (best < 0 || (max_level > 0 && best > max_level))
        expected = -1;
      else if (ties)
        expected = EVAL_TIE;
      else
        expected = rider_of[who];
      if (expected == 0 && m.alive[0] && dist[0][r][c] >= 0 && dist[0][r][c] <= EVAL_OPEN_R)
        ref_near++;
      if (expected == EVAL_TIE)
        ref_tied++;
      else if (expected >= 0)
        ref_terr[expected]++;
      if (got[r * 128 + c] != expected)
        bad_cells++;
    }
  CHECK(bad_cells == 0, "%s: %d cells with different ownership than the reference", tag, bad_cells);
  CHECK(out.near_us == ref_near, "%s: near_us %d, reference %d", tag, out.near_us, ref_near);
  CHECK(out.tied == ref_tied, "%s: tied %d, reference %d", tag, out.tied, ref_tied);
  for (int i = 0; i < n; i++)
    CHECK(out.terr[i] == ref_terr[i], "%s: rider %d territory %d, reference %d", tag, i, out.terr[i], ref_terr[i]);

  /* With no level cap the engine's own voronoi()/evaluate_territory() must agree as well. */
  if (max_level == 0) {
    CHECK(voronoi(m.board, (const int(*)[2])pos, count, owner) == 0, "engine voronoi failed");
    for (int k = 0; k < count; k++) {
      int mine = 0;
      for (int r = 0; r < 128; r++)
        for (int c = 0; c < 128; c++)
          mine += owner[r][c] == k;
      CHECK(mine == out.terr[rider_of[k]], "%s: engine voronoi says %d for rider %d, core %d", tag, mine, rider_of[k],
            out.terr[rider_of[k]]);
    }
    CHECK(evaluate_territory(m.board, (const int(*)[2])pos, count, 0) == out.terr[0], "%s: evaluate_territory differs", tag);
  }

  /* contact: some rider region touches another one. Reference: a free cell, or a head, adjacent to a cell of another owner. */
  /* (checked through reach: no contact means our flood fill sees exactly our territory) */
  if (max_level == 0 && !out.contact)
    CHECK(out.reach == out.terr[0], "%s: no contact but reach %d != territory %d", tag, out.reach, out.terr[0]);
  if (max_level == 0 && out.contact == 0 && out.tied)
    CHECK(0, "%s: tied cells without contact", tag);

  /* Reach and distances (always full, independent of the cap). */
  if (m.alive[0]) {
    CHECK(out.reach == evaluate_reachable_space(m.board, m.row[0], m.col[0]), "%s: reach %d, engine %d", tag, out.reach,
          evaluate_reachable_space(m.board, m.row[0], m.col[0]));
    int nearest = EVAL_INF;
    for (int i = 1; i < n; i++) {
      int expected = -1;
      if (m.alive[i]) {
        for (int k = 0; k < 4; k++) {
          const int dr[4] = {1, 0, -1, 0}, dc[4] = {0, -1, 0, 1};
          int r = (m.row[i] + dr[k] + 128) % 128, c = (m.col[i] + dc[k] + 128) % 128;
          int d = dist[0][r][c];
          if (d >= 0 && (expected < 0 || d + 1 < expected))
            expected = d + 1;
        }
      }
      CHECK(out.dist_opp[i] == expected, "%s: distance to rider %d is %d, reference %d", tag, i, out.dist_opp[i], expected);
      if (expected >= 0 && expected < nearest)
        nearest = expected;
    }
    CHECK(out.nearest == nearest, "%s: nearest %d, reference %d", tag, out.nearest, nearest);
    /* contact_dist: exact whenever ceil(distance / 2) <= level cap, otherwise the regions never touch */
    int expected_cd = (nearest == EVAL_INF || (max_level > 0 && (nearest + 1) / 2 > max_level)) ? EVAL_INF : nearest;
    CHECK(out.contact_dist == expected_cd, "%s: contact_dist %d, expected %d (true distance %d, cap %d)", tag,
          out.contact_dist, expected_cd, nearest, max_level);
  }
}

static void bench(void) {
  static State s;
  static Model m;
  static EvalOut out;
  printf("\ncost per evaluation (this machine, -O2):\n");
  const struct { const char *name; int density, window, riders; } cases[] = {
      {"open board, 16 riders spread", 0, 128, 16},
      {"25% trail, 16 riders spread ", 25, 128, 16},
      {"25% trail, 4 riders         ", 25, 128, 4},
      {"45% trail, 16 riders spread ", 45, 128, 16},
  };
  for (int ci = 0; ci < 4; ci++) {
    int n;
    do
      random_state(&s, &n, cases[ci].density, cases[ci].window);
    while (n != cases[ci].riders && (rng_state ^= rnd(), 1) && 0);
    /* fix the rider count by killing the extra riders' bits */
    s.playern = (1u << cases[ci].riders) - 1;
    n = cases[ci].riders;
    model_init(&m, &s);
    for (int mode = 0; mode < 3; mode++) {
      int levels[3] = {0, 40, 0}, flags[3] = {0, 0, EVAL_WANT_REACH};
      const char *label[3] = {"territory", "territory, cap 40", "territory + reach + distances"};
      int iters = 3000;
      double t0 = now();
      long sink = 0;
      for (int i = 0; i < iters; i++) {
        eval_core(&m, flags[mode], levels[mode], &out);
        sink += out.terr[0];
      }
      double us = (now() - t0) / iters * 1e6;
      printf("  %s  %-30s %7.1f us   (territory[0] = %ld)\n", cases[ci].name, label[mode], us, sink / iters);
    }
  }

  printf("\nstructured boards (16 riders going mostly straight, real engine):\n");
  for (int rounds = 30; rounds <= 300; rounds += (rounds < 100 ? 70 : 100)) {
    structured_state(&s, rounds);
    model_init(&m, &s);
    int alive = model_alive_count(&m), occupied = 0;
    for (int r = 0; r < 128; r++)
      for (int c = 0; c < 128; c++)
        occupied += m.board[r][c];
    for (int mode = 0; mode < 4; mode++) {
      int levels[4] = {0, 20, 40, 0}, flags[4] = {0, 0, 0, EVAL_WANT_REACH};
      const char *label[4] = {"territory", "territory, cap 20", "territory, cap 40", "territory + reach + distances"};
      int iters = 3000;
      double t0 = now();
      for (int i = 0; i < iters; i++)
        eval_core(&m, flags[mode], levels[mode], &out);
      printf("  after %3d rounds (%2d alive, %4.1f%% occupied)  %-30s %7.1f us\n", rounds, alive,
             100.0 * occupied / 16384, label[mode], (now() - t0) / iters * 1e6);
    }
  }
  /* The engine's voronoi for comparison. */
  int n;
  random_state(&s, &n, 25, 128);
  s.playern = (1u << 16) - 1;
  model_init(&m, &s);
  int pos[16][2];
  for (int i = 0; i < 16; i++) {
    pos[i][0] = m.row[i];
    pos[i][1] = m.col[i];
  }
  double t0 = now();
  long sink = 0;
  for (int i = 0; i < 50; i++)
    sink += evaluate_territory(m.board, (const int(*)[2])pos, 16, 0);
  printf("  engine evaluate_territory, 16 riders, 25%% trail:      %7.1f us   (for comparison, %ld)\n",
         (now() - t0) / 50 * 1e6, sink / 50);
}

int main(int argc, char **argv) {
  static State s;
  int n;

  /* 1. Random positions: sparse to dense boards, riders spread out or crowded. */
  for (int t = 0; t < 600; t++) {
    int density = rnd() % 50;
    int window = (t % 3 == 0) ? 8 + rnd() % 8 : 128;
    random_state(&s, &n, density, window);
    char tag[48];
    snprintf(tag, sizeof tag, "trial %d", t);
    compare(&s, n, 0, tag);
    compare(&s, n, 1 + rnd() % 60, tag); /* with a level cap */
  }

  /* 2. The same position again and again (stale tags must not leak between calls). */
  random_state(&s, &n, 20, 128);
  for (int t = 0; t < 40; t++)
    compare(&s, n, (t % 2) ? 0 : 5 + t, "repeat");

  /* 3. Tag wrap-around: start just below the limit so the counter has to reset. */
  random_state(&s, &n, 20, 128);
  for (int t = 0; t < 30; t++) {
    eval_debug_set_tag(0xFFFF0000u - 20 + t * 5);
    compare(&s, n, (t % 2) ? 0 : 30, "wrap");
  }

  /* 4. A tiny hand-made case: two riders facing each other with a gap of 5 free cells. */
  {
    static Model m;
    static EvalOut out;
    memset(&s, 0, sizeof s);
    s.players[0] = 10u | (10u << 8);
    s.players[1] = 10u | (16u << 8);
    s.playern = 3;
    model_init(&m, &s);
    eval_core(&m, EVAL_WANT_REACH, 0, &out);
    /* Between columns 10 and 16 there are 5 free cells; they split 2 / 1 tied / 2 on that row, and the
       rest of the torus is split by the same rule. Check the symmetric facts only. */
    CHECK(out.terr[0] == out.terr[1], "symmetric position gives %d vs %d", out.terr[0], out.terr[1]);
    CHECK(out.dist_opp[1] == 6, "distance between heads 6 apart is %d", out.dist_opp[1]);
    CHECK(out.contact == 1 && out.tied > 0, "contact %d tied %d", out.contact, out.tied);
    CHECK(out.terr[0] + out.terr[1] + out.tied == 128 * 128 - 2, "all free cells are somebody's or tied (%d)",
          out.terr[0] + out.terr[1] + out.tied);
  }

  if (argc > 1 && !strcmp(argv[1], "--bench"))
    bench();

  if (failures) {
    printf("FAILED: %d mismatches\n", failures);
    return 1;
  }
  printf("OK: fused BFS equals the engine's Voronoi cell by cell, with and without a level cap; reach and distances match.\n");
  return 0;
}