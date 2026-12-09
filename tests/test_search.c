/*
 * Tests for agents/minimax/search.h (alpha-beta minimax, fixed depth).
 *   1. On random positions, alpha-beta, plain minimax (no pruning) and an INDEPENDENT reference
 *      search written below on top of State copies (it shares only eval_leaf) return the same value;
 *      the chosen move is as good as the best move of the plain search; the model is left untouched.
 *   2. Hand-made tactics: a single legal move, an avoidable head-on clash, dead-end corridors of
 *      different length (exact mate distances), a boxed-in opponent (forced win), frozen opponents.
 *   3. Pruning visits fewer nodes than the plain search, and the search is deterministic.
 *   ./tests/test_search          run the tests
 *   ./tests/test_search --bench  also print nodes, leaves and time per depth
 * Build and run with:  make test
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../agents/minimax/search.h"
#include "test_util.h"

/* ------------------------------------------------------------------ reference search */
static const int RDR[4] = {1, 0, -1, 0}, RDC[4] = {0, -1, 0, 1}, RTURN[3] = {0, 3, 1}; /* 3 = left (-1 mod 4) */

typedef struct {
  const EvalContext *ctx;
  int depth;
} Ref;

static int ref_alive(const State *s, int p) { return (s->playern >> p) & 1; }

static void ref_target(const State *s, int p, int mv, int *r, int *c, int *d) {
  unsigned u = s->players[p];
  *d = (int)(((u >> 16) & 3) + RTURN[mv]) & 3;
  *r = ((int)(u & 127) + RDR[*d]) & 127;
  *c = ((int)((u >> 8) & 127) + RDC[*d]) & 127;
}

static void ref_apply(State *s, int p, int r, int c, int d) {
  s->players[p] = (unsigned)r | ((unsigned)c << 8) | ((unsigned)d << 16);
  s->board[r][c] = 1;
}

static int ref_node(const State *s, Ref *R, int round, int slot);

static int ref_after(const State *t, Ref *R, int round, int slot) {
  if (!ref_alive(t, 0))
    return -EVAL_MATE + round;
  if ((t->playern & ~1u) == 0)
    return EVAL_MATE - round;
  return ref_node(t, R, round, slot + 1);
}

static int ref_node(const State *s, Ref *R, int round, int slot) {
  static Model leaf_model;
  if (slot > R->ctx->sel_n) {
    if (round >= R->depth) {
      model_init(&leaf_model, s);
      return eval_leaf(&leaf_model, R->ctx, round);
    }
    round++;
    slot = 0;
  }
  if (slot == 0) {
    int best = -SEARCH_INF, any = 0;
    for (int mv = 0; mv < 3; mv++) {
      int r, c, d;
      ref_target(s, 0, mv, &r, &c, &d);
      if (s->board[r][c])
        continue;
      any = 1;
      State t = *s;
      ref_apply(&t, 0, r, c, d);
      int v = ref_after(&t, R, round, 0);
      if (v > best)
        best = v;
    }
    return any ? best : -EVAL_MATE + round;
  }
  int p = R->ctx->sel[slot - 1];
  if (!ref_alive(s, p))
    return ref_node(s, R, round, slot + 1);
  int hr = (int)(s->players[0] & 127), hc = (int)((s->players[0] >> 8) & 127);
  int best = SEARCH_INF, any = 0;
  for (int mv = 0; mv < 3; mv++) {
    int r, c, d;
    ref_target(s, p, mv, &r, &c, &d);
    int clash = s->board[r][c] && r == hr && c == hc;
    if (s->board[r][c] && !clash)
      continue;
    any = 1;
    State t = *s;
    if (clash)
      t.playern &= ~(1u | (1u << p)); /* both riders die, no new trail */
    else
      ref_apply(&t, p, r, c, d);
    int v = ref_after(&t, R, round, slot);
    if (v < best)
      best = v;
  }
  if (!any) { /* boxed in: it dies */
    State t = *s;
    t.playern &= ~(1u << p);
    best = ref_after(&t, R, round, slot);
  }
  return best;
}

/* ------------------------------------------------------------------ helpers */
static State st;
static Model model;

static void clear(void) { memset(&st, 0, sizeof st); }
static void put(int i, int r, int c, int dir) { /* dir: 0 south, 1 west, 2 north, 3 east */
  st.players[i] = (unsigned)r | ((unsigned)c << 8) | ((unsigned)dir << 16);
  st.playern |= 1u << i;
}

static EvalContext ctx_for(int sel_n, const int *sel) {
  EvalContext ctx;
  memset(&ctx, 0, sizeof ctx);
  ctx.w = eval_default_weights();
  ctx.sel_n = sel_n;
  for (int i = 0; i < sel_n; i++)
    ctx.sel[i] = sel[i];
  ctx.cap = 0;
  return ctx;
}

static int same_model(const Model *a, const Model *b) {
  return memcmp(a->board, b->board, sizeof a->board) == 0 && memcmp(a->alive, b->alive, sizeof a->alive) == 0 &&
         memcmp(a->row, b->row, sizeof a->row) == 0 && memcmp(a->col, b->col, sizeof a->col) == 0 &&
         memcmp(a->dir, b->dir, sizeof a->dir) == 0 && a->undo_n == b->undo_n && a->round_start == b->round_start;
}

/* ------------------------------------------------------------------ 1. random positions */
static long total_plain_nodes, total_ab_nodes, total_plain_leaves, total_ab_leaves;

static void test_random(void) {
  static State s;
  static Model m, before;
  long compared = 0, with_opponents = 0, forced_clash_roots = 0;

  for (int t = 0; t < 160; t++) {
    int n;
    random_state(&s, &n, rnd() % 25, (t % 2) ? 128 : 9 + rnd() % 6);
    model_init(&m, &s);
    if (!m.alive[0])
      continue;
    OppSelection sel;
    opp_select(&m, 3, &sel);
    EvalContext ctx;
    eval_context_init(&ctx, &sel);
    ctx.cap = (t % 3 == 0) ? 0 : ctx.cap;

    int k = (int)(rnd() % 4);
    if (k > sel.count)
      k = sel.count;
    ctx.sel_n = k;
    int max_depth = k == 0 ? 5 : (k == 1 ? 3 : (k == 2 ? 2 : (rnd() % 8 == 0 ? 2 : 1)));
    int depth = 1 + (int)(rnd() % max_depth);

    memcpy(&before, &m, sizeof m);
    SearchResult plain, ab;
    search_root(&m, &ctx, depth, 0, &plain);
    CHECK(same_model(&m, &before), "trial %d: plain search changed the model", t);
    search_root(&m, &ctx, depth, 1, &ab);
    CHECK(same_model(&m, &before), "trial %d: alpha-beta search changed the model", t);

    Ref R = {&ctx, depth};
    int ref_value = ref_node(&s, &R, 1, 0);

    CHECK(plain.value == ab.value, "trial %d (k %d depth %d): plain %d, alpha-beta %d", t, k, depth, plain.value, ab.value);
    CHECK(plain.value == ref_value, "trial %d (k %d depth %d): plain %d, reference %d", t, k, depth, plain.value, ref_value);
    if (ab.best_move >= 0) {
      CHECK(plain.move_value[ab.best_move] == plain.value, "trial %d: alpha-beta chose a move worth %d, best is %d", t,
            plain.move_value[ab.best_move], plain.value);
      CHECK(ab.move_value[ab.best_move] == ab.value, "trial %d: reported value of the chosen move differs", t);
    }
    /* every legal root move's exact value (plain search) equals the reference for that move */
    for (int mv = 0; mv < 3; mv++) {
      int r, c, d;
      ref_target(&s, 0, mv, &r, &c, &d);
      if (s.board[r][c]) {
        CHECK(plain.move_value[mv] == SEARCH_NONE, "trial %d: move %d is illegal but has a value", t, mv);
        continue;
      }
      State after = s;
      ref_apply(&after, 0, r, c, d);
      CHECK(plain.move_value[mv] == ref_after(&after, &R, 1, 0), "trial %d: move %d plain %d, reference %d", t, mv,
            plain.move_value[mv], ref_after(&after, &R, 1, 0));
    }
    CHECK(ab.leaves <= plain.leaves && ab.nodes <= plain.nodes, "trial %d: pruning visited more nodes (%ld vs %ld)", t,
          ab.nodes, plain.nodes);
    total_plain_nodes += plain.nodes;
    total_ab_nodes += ab.nodes;
    total_plain_leaves += plain.leaves;
    total_ab_leaves += ab.leaves;
    compared++;
    with_opponents += k > 0;
    forced_clash_roots += plain.value <= -EVAL_MATE / 2;
  }
  printf("random positions: %ld searches (%ld with modelled opponents, %ld with a forced loss) agree: alpha-beta = plain = reference\n",
         compared, with_opponents, forced_clash_roots);
}

/* ------------------------------------------------------------------ 2. hand-made tactics */
static void test_tactics(void) {
  SearchResult r;
  EvalContext ctx;

  /* a. one legal move */
  clear();
  put(0, 64, 64, 2); /* north: forward (63,64), left (64,63), right (64,65) */
  put(1, 100, 100, 2);
  st.board[63][64] = st.board[64][63] = 1;
  model_init(&model, &st);
  ctx = ctx_for(1, (int[]){1});
  search_root(&model, &ctx, 3, 1, &r);
  CHECK(r.best_move == 2, "single legal move: chose %d", r.best_move);
  CHECK(r.move_value[0] == SEARCH_NONE && r.move_value[1] == SEARCH_NONE && r.move_value[2] != SEARCH_NONE,
        "only the legal move gets a value");

  /* b. no legal move at all: dead in round 1 */
  clear();
  put(0, 64, 64, 2);
  put(1, 100, 100, 2);
  st.board[63][64] = st.board[64][63] = st.board[64][65] = 1;
  model_init(&model, &st);
  search_root(&model, &ctx, 3, 1, &r);
  CHECK(r.best_move == -1 && r.value == -EVAL_MATE + 1, "boxed in: move %d value %d", r.best_move, r.value);

  /* c. an avoidable head-on clash: the opponent two cells ahead can enter our forward cell */
  clear();
  put(0, 50, 50, 2);
  put(1, 48, 50, 0); /* faces south, so its forward cell is (49,50), the same as ours */
  st.board[51][50] = 1;
  model_init(&model, &st);
  ctx = ctx_for(1, (int[]){1});
  for (int depth = 1; depth <= 3; depth++) {
    search_root(&model, &ctx, depth, 0, &r);
    CHECK(r.move_value[0] == -EVAL_MATE + 1, "depth %d: stepping into the clash is worth %d, expected loss in round 1",
          depth, r.move_value[0]);
    CHECK(r.best_move == 1 || r.best_move == 2, "depth %d: chose %d, should dodge", depth, r.best_move);
    CHECK(r.value > -EVAL_MATE / 2, "depth %d: a safe move exists (value %d)", depth, r.value);
  }
  ctx = ctx_for(0, NULL); /* opponent frozen: the clash is not seen, forward is not a forced loss */
  search_root(&model, &ctx, 2, 0, &r);
  CHECK(r.move_value[0] > -EVAL_MATE / 2, "frozen opponent: forward should not be a forced loss (%d)", r.move_value[0]);

  /* d. two dead-end corridors: forward is 5 cells long, left is 2 cells long */
  clear();
  put(0, 64, 64, 2);
  put(1, 100, 100, 2);
  st.board[65][64] = st.board[64][65] = 1; /* behind us, to our right */
  for (int row = 59; row <= 63; row++)
    st.board[row][63] = st.board[row][65] = 1; /* forward corridor walls */
  st.board[58][64] = 1;                        /* its cap */
  st.board[65][63] = st.board[63][62] = st.board[65][62] = 1; /* left corridor walls */
  st.board[64][61] = 1;                                       /* its cap */
  model_init(&model, &st);
  ctx = ctx_for(1, (int[]){1});
  search_root(&model, &ctx, 7, 0, &r);
  CHECK(r.move_value[0] == -EVAL_MATE + 6, "long corridor: dead in round 6, got %d", r.move_value[0]);
  CHECK(r.move_value[1] == -EVAL_MATE + 3, "short corridor: dead in round 3, got %d", r.move_value[1]);
  CHECK(r.best_move == 0, "should prefer dying later (chose %d)", r.best_move);
  search_root(&model, &ctx, 5, 0, &r); /* the horizon hits first: the leaf must report the same mate distance */
  CHECK(r.move_value[0] == -EVAL_MATE + 6, "depth 5: leaf sees certain death, got %d", r.move_value[0]);
  search_root(&model, &ctx, 4, 1, &r);
  CHECK(r.best_move == 0 && r.value > -EVAL_MATE / 2, "depth 4: long corridor is not yet lost (move %d, value %d)",
        r.best_move, r.value);

  /* e. a boxed-in opponent dies on its forced move: we win in round 1 */
  clear();
  put(0, 64, 64, 2);
  put(1, 100, 100, 2);
  st.board[99][100] = st.board[100][99] = st.board[100][101] = 1;
  model_init(&model, &st);
  ctx = ctx_for(1, (int[]){1});
  for (int depth = 1; depth <= 3; depth++) {
    search_root(&model, &ctx, depth, 1, &r);
    CHECK(r.value == EVAL_MATE - 1, "depth %d: boxed-in opponent, value %d expected %d", depth, r.value, EVAL_MATE - 1);
  }
  ctx = ctx_for(0, NULL);
  search_root(&model, &ctx, 2, 1, &r);
  CHECK(r.value < EVAL_MATE / 2, "frozen opponent never dies in the search (value %d)", r.value);

  /* f. deterministic: the same search twice */
  SearchResult r2;
  ctx = ctx_for(1, (int[]){1});
  search_root(&model, &ctx, 3, 1, &r);
  search_root(&model, &ctx, 3, 1, &r2);
  CHECK(r.best_move == r2.best_move && r.value == r2.value && r.nodes == r2.nodes, "search is not deterministic");
  printf("tactics: single move, boxed in, avoidable clash, corridors (mate distance 6 vs 3), forced win, frozen opponent, determinism\n");
}

/* ------------------------------------------------------------------ 3. iterative deepening and the deadline */
static int move_is_legal(const Model *m, int mv) {
  const int d = (m->dir[0] + MODEL_TURN[mv] + 4) & 3;
  return !m->board[(m->row[0] + MODEL_DROW[d]) & 127][(m->col[0] + MODEL_DCOL[d]) & 127];
}

static void test_iterative(void) {
  static State s;
  static Model m, before;
  IterResult it;

  /* a) no deadline: depth D is completed and equals the fixed-depth search (value and best move) */
  long compared = 0;
  for (int t = 0; t < 60; t++) {
    int n;
    random_state(&s, &n, rnd() % 25, (t % 2) ? 128 : 9 + rnd() % 6);
    model_init(&m, &s);
    if (!m.alive[0])
      continue;
    OppSelection sel;
    opp_select(&m, 3, &sel);
    EvalContext ctx;
    eval_context_init(&ctx, &sel);
    int k = (int)(rnd() % 3);
    ctx.sel_n = k < sel.count ? k : sel.count;
    const int D = ctx.sel_n == 0 ? 5 : (ctx.sel_n == 1 ? 3 : 2);
    memcpy(&before, &m, sizeof m);
    search_iterative(&m, &ctx, 0, D, &it);
    CHECK(same_model(&m, &before), "iterative %d: model changed", t);
    SearchResult ref;
    search_root(&m, &ctx, it.depth, 0, &ref); /* plain, at the depth the iteration finished */
    CHECK(it.depth == D || it.value >= EVAL_MATE - 1000 || it.value <= -EVAL_MATE + 1000 || ref.best_move < 0,
          "iterative %d: stopped at depth %d of %d without a decided game (value %d)", t, it.depth, D, it.value);
    CHECK(it.value == ref.value, "iterative %d (depth %d): value %d, fixed-depth %d", t, it.depth, it.value, ref.value);
    if (it.best_move >= 0)
      CHECK(ref.move_value[it.best_move] == ref.value, "iterative %d: move %d is worth %d, best is %d", t, it.best_move,
            ref.move_value[it.best_move], ref.value);
    CHECK(!it.partial, "iterative %d: partial answer without a deadline", t);
    compared++;
  }
  printf("iterative deepening: %ld searches without deadline equal the fixed-depth search\n", compared);

  /* b) a deadline that has already passed: nothing completes, nothing breaks, the model is intact */
  structured_state(&s, 30);
  model_init(&m, &s);
  OppSelection sel;
  opp_select(&m, 3, &sel);
  EvalContext ctx;
  eval_context_init(&ctx, &sel);
  ctx.sel_n = sel.count < 2 ? sel.count : 2;
  memcpy(&before, &m, sizeof m);
  search_iterative(&m, &ctx, now() - 1.0, 30, &it);
  CHECK(it.depth == 0 && it.best_move == -1, "expired deadline: depth %d move %d", it.depth, it.best_move);
  CHECK(same_model(&m, &before), "expired deadline: model changed");

  /* c) real deadlines on a busy position: on time, legal, restored, consistent with the completed depth */
  ctx.sel_n = sel.count < 1 ? sel.count : 1;
  SearchResult plain4;
  search_root(&m, &ctx, 4, 0, &plain4); /* exact per-move values at depth 4, to judge partial answers */
  int partial_hits = 0, runs = 0, late = 0;
  double worst_overshoot = 0;
  for (int ms = 4; ms <= 80; ms += 2) {
    const double t0 = now(), deadline = t0 + ms * 1e-3;
    search_iterative(&m, &ctx, deadline, 30, &it);
    const double over = now() - deadline;
    runs++;
    if (over > worst_overshoot)
      worst_overshoot = over;
    late += over > 0.012;
    CHECK(same_model(&m, &before), "deadline %d ms: model changed", ms);
    CHECK(it.best_move < 0 || move_is_legal(&m, it.best_move), "deadline %d ms: illegal move %d", ms, it.best_move);
    if (it.depth == 0)
      continue;
    SearchResult exact, ab;
    search_root(&m, &ctx, it.depth, 1, &ab);
    if (!it.partial) {
      CHECK(it.value == ab.value, "deadline %d ms: value %d at depth %d, fixed-depth %d", ms, it.value, it.depth, ab.value);
    } else {
      partial_hits++;
      /* an interrupted depth may only change the answer to a move at least as good at that depth */
      if (it.depth + 1 == 4) {
        EvalContext c2 = ctx;
        IterResult prev;
        search_iterative(&m, &c2, 0, it.depth, &prev);
        CHECK(plain4.move_value[it.best_move] >= plain4.move_value[prev.best_move],
              "deadline %d ms: partial move %d worth %d is worse than previous best %d worth %d", ms, it.best_move,
              plain4.move_value[it.best_move], prev.best_move, plain4.move_value[prev.best_move]);
      }
    }
    (void)exact;
  }
  /* d) interrupted root searches: whatever finished must be exact and sound, even when the cut is mid-way */
  {
    long cut = 0, changed = 0;
    for (int t = 0; t < 120; t++) {
      int n;
      random_state(&s, &n, 5 + rnd() % 15, 10 + rnd() % 8);
      model_init(&m, &s);
      if (!m.alive[0])
        continue;
      OppSelection sl;
      opp_select(&m, 3, &sl);
      EvalContext c3;
      eval_context_init(&c3, &sl);
      c3.sel_n = sl.count < 1 ? sl.count : 1;
      const int depth = 3;
      SearchResult exact, full, part;
      search_root(&m, &c3, depth, 0, &exact);
      if (exact.best_move < 0)
        continue;
      int first = -1; /* the move a full-depth search with this ordering would look at first */
      for (int mv = 0; mv < 3 && first < 0; mv++)
        if (move_is_legal(&m, mv))
          first = mv;
      /* ask for a different first move: the one with the lowest exact value, to make a change likely */
      int worst = first;
      for (int mv = 0; mv < 3; mv++)
        if (exact.move_value[mv] != SEARCH_NONE && exact.move_value[mv] < exact.move_value[worst])
          worst = mv;
      double t0 = now();
      search_root_ex(&m, &c3, depth, 1, worst, 0, &full);
      const double full_s = now() - t0;
      t0 = now();
      const int aborted = search_root_ex(&m, &c3, depth, 1, worst, t0 + full_s * (0.15 + 0.7 * (rnd() % 100) / 100.0), &part);
      if (!aborted || part.complete_moves < 1)
        continue;
      cut++;
      CHECK(part.move_value[worst] == exact.move_value[worst], "cut %d: first move value %d, exact %d", t, part.move_value[worst],
            exact.move_value[worst]);
      CHECK(exact.move_value[part.best_move] >= exact.move_value[worst], "cut %d: chose %d (worth %d) over the first move (worth %d)",
            t, part.best_move, exact.move_value[part.best_move], exact.move_value[worst]);
      CHECK(part.move_value[part.best_move] == exact.move_value[part.best_move], "cut %d: best move value not exact", t);
      changed += part.best_move != worst;
    }
    CHECK(cut >= 5 && changed >= 1, "interrupted searches: %ld cut mid-way, %ld changed the move", cut, changed);
    printf("interrupted root searches: %ld cut mid-way, %ld of them switched to a better move; all exact and sound\n", cut, changed);
  }
  CHECK(late == 0, "%d of %d searches ended more than 12 ms after their deadline (worst %.1f ms)", late, runs, worst_overshoot * 1e3);
  printf("deadline: %d runs from 4 to 80 ms, worst overshoot %.2f ms, %d answers improved by an interrupted depth\n", runs,
         worst_overshoot * 1e3, partial_hits);
}

/* ------------------------------------------------------------------ bench */
static void bench(void) {
  static State s;
  static Model m;
  printf("\nfixed-depth search on structured positions (alpha-beta, default weights):\n");
  for (int rounds = 30; rounds <= 100; rounds += 70) {
    structured_state(&s, rounds);
    model_init(&m, &s);
    OppSelection sel;
    opp_select(&m, 3, &sel);
    for (int k = 0; k <= 3 && k <= sel.count; k++) {
      EvalContext ctx;
      eval_context_init(&ctx, &sel);
      ctx.sel_n = k;
      for (int depth = 1; depth <= 7; depth++) {
        SearchResult r;
        double t0 = now();
        search_root(&m, &ctx, depth, 1, &r);
        double ms = (now() - t0) * 1e3;
        printf("  after %3d rounds, k=%d (%d reachable opponents), depth %d: %9ld nodes %9ld leaves %8.1f ms  (%.0f leaves/s)\n",
               rounds, k, sel.connected, depth, r.nodes, r.leaves, ms, r.leaves / (ms / 1e3 + 1e-9));
        if (ms > 2500)
          break;
      }
    }
  }
}

int main(int argc, char **argv) {
  test_tactics();
  test_random();
  test_iterative();
  CHECK(total_ab_nodes < total_plain_nodes, "pruning saved nothing (%ld vs %ld nodes)", total_ab_nodes, total_plain_nodes);
  printf("pruning: %ld nodes / %ld leaves with alpha-beta against %ld / %ld without (%.0f%% of the leaves)\n", total_ab_nodes,
         total_ab_leaves, total_plain_nodes, total_plain_leaves, 100.0 * (double)total_ab_leaves / (double)total_plain_leaves);
  if (argc > 1 && !strcmp(argv[1], "--bench"))
    bench();
  if (failures) {
    printf("FAILED: %d mismatches\n", failures);
    return 1;
  }
  printf("OK: alpha-beta equals plain minimax and the independent reference; iterative deepening and deadline behave as expected.\n");
  return 0;
}