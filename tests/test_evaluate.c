/*
 * Tests for agents/minimax/evaluate.h (terminal scores and the heuristic terms).
 *   - terminal scores and their ordering (die later / win sooner is better);
 *   - the collision-risk count equals engine/utils.c opponent_can_reach() on thousands of positions;
 *   - with only the territory term the score is exactly antisymmetric when two riders swap roles;
 *   - each term behaves as documented (distance, risk, openness, territory advantage);
 *   - evaluation never modifies the model and is unchanged by a make/unmake round trip.
 *   ./tests/test_evaluate          run the tests
 *   ./tests/test_evaluate --bench  also print the cost per evaluation
 * Build and run with:  make test
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../agents/minimax/evaluate.h"
#include "../engine/utils.h"
#include "test_util.h"

static State st;
static Model model;

static void clear(void) { memset(&st, 0, sizeof st); }
static void put(int i, int r, int c, int dir) {
  st.players[i] = (unsigned)r | ((unsigned)c << 8) | ((unsigned)dir << 16);
  st.playern |= 1u << i;
}
/* directions: 0 south, 1 west, 2 north, 3 east */

static EvalContext make_ctx(int sel_n, const int *sel, EvalWeights w, int cap) {
  EvalContext ctx;
  memset(&ctx, 0, sizeof ctx);
  ctx.w = w;
  ctx.sel_n = sel_n;
  for (int i = 0; i < sel_n; i++)
    ctx.sel[i] = sel[i];
  ctx.cap = cap;
  return ctx;
}

static EvalWeights only(int terr, int reach, int dist, int risk, int open) {
  EvalWeights w = eval_default_weights();
  w.terr = terr;
  w.reach = reach;
  w.dist = dist;
  w.risk = risk;
  w.open = open;
  return w;
}

static void test_terminal(void) {
  int score;
  EvalContext ctx = make_ctx(1, (int[]){1}, eval_default_weights(), 0);

  /* we are dead */
  clear();
  put(1, 60, 60, 2);
  model_init(&model, &st);
  CHECK(eval_terminal(&model, 5, &score) && score == -EVAL_MATE + 5, "dead us gives %d", score);
  CHECK(eval_leaf(&model, &ctx, 9) == -EVAL_MATE + 9, "eval_leaf of a dead position");
  CHECK(eval_leaf(&model, &ctx, 9) > eval_leaf(&model, &ctx, 3), "dying later must score higher");

  /* every opponent is dead */
  clear();
  put(0, 10, 10, 2);
  model_init(&model, &st);
  CHECK(eval_terminal(&model, 4, &score) && score == EVAL_MATE - 4, "won position gives %d", score);
  CHECK(eval_leaf(&model, &ctx, 2) > eval_leaf(&model, &ctx, 8), "winning sooner must score higher");

  /* alive with opponents: not terminal */
  clear();
  put(0, 10, 10, 2);
  put(1, 60, 60, 2);
  model_init(&model, &st);
  CHECK(!eval_terminal(&model, 0, &score), "a normal position is not terminal");

  /* no legal move: all three cells ahead, left and right are occupied -> certain death next round */
  clear();
  put(0, 20, 20, 2);
  put(1, 60, 60, 2);
  st.board[19][20] = st.board[20][19] = st.board[20][21] = 1;
  model_init(&model, &st);
  CHECK(eval_leaf(&model, &ctx, 3) == -EVAL_MATE + 4, "boxed in gives %d", eval_leaf(&model, &ctx, 3));
  CHECK(eval_leaf(&model, &ctx, 3) < -EVAL_MATE / 2, "boxed in must look like a loss");
  /* and a heuristic score never reaches the mate range */
  clear();
  put(0, 20, 20, 2);
  put(1, 60, 60, 2);
  model_init(&model, &st);
  int h = eval_leaf(&model, &ctx, 0);
  CHECK(h > -EVAL_MATE / 2 && h < EVAL_MATE / 2, "heuristic score %d is in the mate range", h);
}

static void test_risk_against_engine(void) {
  static State s;
  static Model m;
  long positions = 0, risky_total = 0;
  for (int t = 0; t < 20000; t++) {
    int n;
    random_state(&s, &n, rnd() % 30, 6 + rnd() % 6); /* crowded: heads often next to each other */
    model_init(&m, &s);
    if (!m.alive[0])
      continue;
    int legal, risky;
    eval_moves(&m, &legal, &risky);

    int ref_legal = 0, ref_risky = 0;
    for (int move = 0; move < 3; move++) {
      ui row, col;
      int dir = (m.dir[0] + MODEL_TURN[move] + 4) & 3;
      move_xy(m.row[0], m.col[0], dir, &row, &col);
      if (s.board[row][col])
        continue;
      ref_legal++;
      ref_risky += opponent_can_reach(&s, (int)row, (int)col);
    }
    CHECK(legal == ref_legal && risky == ref_risky, "trial %d: legal/risky %d/%d, engine %d/%d", t, legal, risky,
          ref_legal, ref_risky);
    positions++;
    risky_total += ref_risky;
  }
  printf("risk term: %ld positions compared with opponent_can_reach, %ld risky moves among them\n", positions,
         risky_total);
}

static void test_antisymmetry(void) {
  static State s, swapped;
  static Model a, b;
  long compared = 0;
  EvalWeights w = only(16, 0, 0, 0, 0); /* territory only */
  for (int t = 0; t < 3000; t++) {
    int n;
    random_state(&s, &n, rnd() % 35, (t % 3) ? 128 : 10 + rnd() % 10);
    if (!((s.playern & 3u) == 3u))
      continue;
    swapped = s;
    swapped.players[0] = s.players[1];
    swapped.players[1] = s.players[0];
    model_init(&a, &s);
    model_init(&b, &swapped);
    EvalContext ca = make_ctx(1, (int[]){1}, w, 0), cb = make_ctx(1, (int[]){1}, w, 0);
    int sa = eval_leaf(&a, &ca, 0), sb = eval_leaf(&b, &cb, 0);
    int ta = sa > -EVAL_MATE / 2, tb = sb > -EVAL_MATE / 2; /* skip positions where someone has no move */
    if (!ta || !tb)
      continue;
    CHECK(sa == -sb, "trial %d: score %d, with the two riders swapped %d", t, sa, sb);
    compared++;
  }
  printf("antisymmetry: %ld positions, territory-only score negates exactly when the two riders swap\n", compared);
}

static void test_terms(void) {
  EvalContext ctx;

  /* distance term: ahead -> closer is better, behind -> closer is worse, even -> neutral, far -> neutral */
  EvalWeights w = eval_default_weights();
  CHECK(eval_distance_term(&w, 8, 2) > eval_distance_term(&w, 8, 6), "ahead: closer should be better");
  CHECK(eval_distance_term(&w, -8, 2) < eval_distance_term(&w, -8, 6), "behind: closer should be worse");
  CHECK(eval_distance_term(&w, 0, 3) == 0, "even territory: distance term is neutral");
  CHECK(eval_distance_term(&w, 8, w.dist_range) == 0 && eval_distance_term(&w, -8, 99) == 0, "far is neutral");
  CHECK(eval_distance_term(&w, 80, 3) == eval_distance_term(&w, 8, 3), "term saturates at dist_scale");
  CHECK(eval_distance_term(&w, 4, 3) * 2 == eval_distance_term(&w, 8, 3), "half the lead gives half the term");
  w.dist = 0;
  CHECK(eval_distance_term(&w, 8, 2) == 0, "weight 0 switches the term off");

  /* risk term: the opponent at (49,51) can step onto our forward cell (49,50) unless it heads east */
  for (int heading = 0; heading < 4; heading++) {
    clear();
    put(0, 50, 50, 2); /* we face north: forward (49,50), left (50,49), right (50,51) */
    put(1, 49, 51, heading);
    st.board[51][50] = 1; /* our trail behind us */
    model_init(&model, &st);
    int legal, risky;
    eval_moves(&model, &legal, &risky);
    /* it can enter (49,50) from (49,51) iff that is ahead, left or right of it: all headings but east (3) */
    int fwd = (heading != 3);
    /* (50,51) is directly below (49,51): enterable unless heading north (2) */
    int right = (heading != 2);
    CHECK(legal == 3 && risky == fwd + right, "heading %d: legal %d risky %d expected risky %d", heading, legal, risky,
          fwd + right);
    ctx = make_ctx(1, (int[]){1}, only(0, 0, 0, 120, 0), 0);
    int score = eval_leaf(&model, &ctx, 0);
    CHECK(score == -120 * (fwd + right), "risk-only score %d for heading %d", score, heading);
  }

  /* openness term: a one-wide corridor scores below an open field (everything else equal) */
  clear();
  put(0, 64, 64, 2);
  put(1, 100, 100, 2);
  model_init(&model, &st);
  ctx = make_ctx(1, (int[]){1}, only(0, 0, 0, 0, 3), 0);
  int open_score = eval_leaf(&model, &ctx, 0);
  clear();
  put(0, 64, 64, 2);
  put(1, 100, 100, 2);
  for (int r = 40; r < 90; r++) {
    st.board[r][63] = 1;
    st.board[r][65] = 1;
  }
  model_init(&model, &st);
  int corridor_score = eval_leaf(&model, &ctx, 0);
  EvalOut out;
  eval_territory(&model, 0, &out);
  CHECK(corridor_score < open_score, "corridor %d should score below open field %d", corridor_score, open_score);
  CHECK(corridor_score == -3 * (50 - out.near_us), "openness formula: score %d, near_us %d", corridor_score, out.near_us);
  CHECK(out.near_us < 15, "a corridor leaves few cells within 5 steps (%d)", out.near_us);

  /* territory advantage: the same two riders, but separated by two full walls into a big and a small band */
  for (int swap = 0; swap < 2; swap++) {
    clear();
    put(0, 64, swap ? 100 : 64, 2);
    put(1, 64, swap ? 64 : 100, 2);
    for (int r = 0; r < 128; r++)
      st.board[r][80] = st.board[r][120] = 1; /* bands: columns 81..119 (39 wide) and the other 87 columns */
    model_init(&model, &st);
    ctx = make_ctx(1, (int[]){1}, eval_default_weights(), 0);
    int sc = eval_leaf(&model, &ctx, 0);
    if (!swap)
      open_score = sc; /* we are in the big band */
    else
      CHECK(open_score > sc && open_score > 0 && sc < 0, "big band %d should beat small band %d", open_score, sc);
  }
}

static void test_purity(void) {
  static State s;
  static Model m, copy;
  EvalContext ctx;
  for (int t = 0; t < 500; t++) {
    int n;
    random_state(&s, &n, rnd() % 30, (t % 2) ? 128 : 12);
    model_init(&m, &s);
    if (!m.alive[0])
      continue;
    OppSelection sel;
    opp_select(&m, 3, &sel);
    eval_context_init(&ctx, &sel);
    memcpy(&copy, &m, sizeof m);
    int first = eval_leaf(&m, &ctx, 2), second = eval_leaf(&m, &ctx, 2);
    CHECK(first == second, "trial %d: two evaluations differ (%d vs %d)", t, first, second);
    CHECK(memcmp(m.board, copy.board, sizeof m.board) == 0 && memcmp(m.alive, copy.alive, sizeof m.alive) == 0 &&
              memcmp(m.row, copy.row, sizeof m.row) == 0 && m.undo_n == copy.undo_n,
          "trial %d: evaluation modified the model", t);

    /* a make/unmake round trip on our own move must not change the value */
    int mv = (int)(rnd() % 3);
    if (model_move_is_free(&m, 0, mv)) {
      model_make(&m, 0, mv, 1);
      model_unmake(&m);
      CHECK(eval_leaf(&m, &ctx, 2) == first, "trial %d: value changed after make/unmake", t);
    }
  }
}

static void bench(void) {
  static State s;
  static Model m;
  EvalContext ctx;
  printf("\ncost per eval_leaf (default weights, cap from the root distance), structured boards:\n");
  for (int rounds = 30; rounds <= 200; rounds += (rounds < 100 ? 70 : 100)) {
    structured_state(&s, rounds);
    model_init(&m, &s);
    OppSelection sel;
    opp_select(&m, 3, &sel);
    eval_context_init(&ctx, &sel);
    for (int variant = 0; variant < 2; variant++) {
      ctx.w.reach = variant ? 0 : 2;
      int iters = 3000;
      long sink = 0;
      double t0 = now();
      for (int i = 0; i < iters; i++)
        sink += eval_leaf(&m, &ctx, 1);
      printf("  after %3d rounds, %d opponents modelled, cap %2d, contact %s  %-14s %7.1f us   (score %ld)\n", rounds,
             sel.count, ctx.cap, sel.connected ? "possible" : "none    ", variant ? "without reach" : "with reach",
             (now() - t0) / iters * 1e6, sink / iters);
    }
  }
}

int main(int argc, char **argv) {
  test_terminal();
  test_terms();
  test_risk_against_engine();
  test_antisymmetry();
  test_purity();
  if (argc > 1 && !strcmp(argv[1], "--bench"))
    bench();
  if (failures) {
    printf("FAILED: %d mismatches\n", failures);
    return 1;
  }
  printf("OK: terminal scores, risk count (vs the engine), antisymmetry, each term and purity all check out.\n");
  return 0;
}