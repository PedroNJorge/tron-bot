#include "minimax.h"
#include "../../engine/evaluation.h"
#include "opponents.h"
#include "search.h"
#include "fill.h"
#include "../chambers_edges_parity.h"

// Safe fallback move: legal, then low collision risk, then most reachable space.
// Used as the answer if not even search depth 1 finished (a budget of a few microseconds).
static int safe_move(const State *state) {
  const int turns[3] = {0, -1, 1};
  ui packed = state->players[0];
  ui row = packed & 127, column = (packed >> 8) & 127;
  int heading = (packed >> 16) & 3;
  int best_move = 0, best_risk = 2, best_score = -1;

  for (int move = 0; move < 3; move++) {
    int direction = (heading + turns[move] + 4) & 3;
    ui next_row, next_column;
    move_xy(row, column, direction, &next_row, &next_column);
    if (state->board[next_row][next_column])
      continue;

    int risk = opponent_can_reach(state, next_row, next_column);
    State next = *state;
    next.board[next_row][next_column] = 1;
    int score = evaluate_reachable_space(next.board, next_row, next_column);
    if (risk < best_risk || (risk == best_risk && score > best_score)) {
      best_risk = risk;
      best_score = score;
      best_move = move;
    }
  }
  return best_move;
}

enum { MODE_ISOLATED = 0, MODE_CONTESTED = 1 };
static int last_mode = -1;
static int last_depth = 0, last_k = 0, last_partial = 0;
static long last_nodes = 0;
static double last_ms = 0;

/* Which branch the last call took: 0 = isolated, 1 = contested, -1 = none yet. For diagnostics. */
int minimax_last_mode(void) { return last_mode; }
/* Diagnostics of the last contested search: deepest completed depth, opponents modelled, nodes, ms used. */
int minimax_last_depth(void) { return last_depth; }
int minimax_last_k(void) { return last_k; }
int minimax_last_partial(void) { return last_partial; }
long minimax_last_nodes(void) { return last_nodes; }
double minimax_last_ms(void) { return last_ms; }

/*
 * Tunable parameters (ablations in step 9 change them through minimax_configure).
 *   k_max      most opponents modelled as adversaries. The tree grows like (3 * 3^k)^depth.
 *   near       an opponent is worth modelling only if its path distance to us is at most this.
 *              If even the nearest is farther, the position is treated as isolated.
 *   max_depth  upper limit of the iterative deepening.
 */
static int cfg_k_max = 2, cfg_near = 20, cfg_max_depth = 30;

void minimax_configure(int k_max, int near, int max_depth) {
  if (k_max >= 0 && k_max <= OPP_DEFAULT_K)
    cfg_k_max = k_max;
  if (near >= 0)
    cfg_near = near;
  if (max_depth >= 1)
    cfg_max_depth = max_depth;
}

/* Time the endgame filler may use per move, in ms (0 = use the one-move chambers agent instead). */
static int cfg_fill_ms = 10;
static int last_fill_depth = 0;

void minimax_configure_fill(int fill_ms) {
  if (fill_ms >= 0)
    cfg_fill_ms = fill_ms;
}
/* Depth the endgame filler completed on the last isolated move (0 = it was not used). */
int minimax_last_fill_depth(void) { return last_fill_depth; }

static double clock_s(void) { return search_clock(); }

/*
 * Dispatcher.
 *   isolated  - no opponent can reach us at all (walls only grow, so this is permanent): the job is
 *               to fill our region efficiently. fill.h does a short lookahead on top of the
 *               chambers/parity estimate (it never plays worse than the one-move chambers agent
 *               on the benchmark positions). If opponents exist but none is within `near` steps,
 *               the one-move chambers agent plays, as it is cheap and cautious.
 *   contested - an opponent is close: iterative-deepening alpha-beta search against the k nearest
 *               opponents (k adapts to how many are close), using budget_ms of wall-clock time.
 *               The answer is always that of the last completed depth; until depth 1 is done it
 *               is safe_move. The same code path never exceeds the deadline by more than a few
 *               leaf evaluations (about 16 nodes between clock checks).
 */
int choose_minimax_move(const State *state, int budget_ms) {
  if (!state || !(state->playern & 1u))
    return 0;
  const double t0 = clock_s();

  static Model model; /* too large for the stack */
  static OppSelection sel;
  static EvalContext ctx;
  static IterResult it;
  model_init(&model, state);
  opp_select(&model, OPP_DEFAULT_K, &sel);

  last_fill_depth = 0;
  if (sel.connected == 0) { /* nobody can ever reach us: just survive as long as possible */
    last_mode = MODE_ISOLATED;
    if (cfg_fill_ms > 0) {
      FillResult fr;
      fill_choose(state, budget_ms > 0 && budget_ms < cfg_fill_ms ? budget_ms : cfg_fill_ms, 60, &fr);
      if (fr.depth >= 1 || fr.exact) {
        last_fill_depth = fr.depth;
        return fr.move;
      }
    }
    return choose_chambers_edges_parity_move(state);
  }
  const int near = opp_within(&sel, cfg_near);
  if (near == 0 || cfg_k_max == 0) { /* opponents exist but are far: keep the safe one-move agent */
    last_mode = MODE_ISOLATED;
    return choose_chambers_edges_parity_move(state);
  }

  last_mode = MODE_CONTESTED;
  eval_context_init(&ctx, &sel);
  ctx.sel_n = near < cfg_k_max ? near : cfg_k_max;
  last_k = ctx.sel_n;

  const double budget = budget_ms > 0 ? budget_ms * 1e-3 : 1e-3;
  search_iterative(&model, &ctx, t0 + budget, cfg_max_depth, &it);
  last_depth = it.depth;
  last_nodes = it.nodes;
  last_partial = it.partial;
  last_ms = (clock_s() - t0) * 1e3;
  return it.best_move < 0 ? safe_move(state) : it.best_move;
}

/*
 * Inspection helper (used by tests and tools/opponent_stats.py, not by play):
 * the max_k nearest reachable opponents of player 0 by path distance.
 * Returns how many were selected; players[] and dists[] must hold max_k ints.
 * If connected is not NULL it receives the number of opponents we can reach.
 */
int minimax_select_opponents(const State *state, int max_k, int *players, int *dists, int *connected) {
  static Model model; /* too large for the stack */
  static OppSelection sel;
  if (!state || max_k < 0 || max_k > MAX_P)
    return -1;
  model_init(&model, state);
  opp_select(&model, max_k, &sel);
  for (int k = 0; k < sel.count; k++) {
    players[k] = sel.player[k];
    dists[k] = sel.dist[k];
  }
  if (connected)
    *connected = sel.connected;
  return sel.count;
}

/*
 * Fixed-depth search from the root, for tests and experiments.
 *   k       opponents modelled as adversaries (clamped to the reachable ones, at most 3)
 *   prune   1 = alpha-beta, 0 = plain minimax
 * Fills move_values[3] (SEARCH_NONE for illegal moves) and stats = {nodes, leaves}.
 * Returns the best move, or -1 if we have no legal move.
 */
int minimax_search(const State *state, int depth, int k, int prune, int *move_values, long *stats) {
  static Model model;
  static OppSelection sel;
  static EvalContext ctx;
  static SearchResult res;
  if (!state || !(state->playern & 1u) || depth < 1 || k < 0)
    return -1;
  model_init(&model, state);
  opp_select(&model, OPP_DEFAULT_K, &sel);
  eval_context_init(&ctx, &sel);
  ctx.sel_n = k < sel.count ? k : sel.count;
  search_root(&model, &ctx, depth, prune, &res);
  if (move_values)
    for (int i = 0; i < 3; i++)
      move_values[i] = res.move_value[i];
  if (stats) {
    stats[0] = res.nodes;
    stats[1] = res.leaves;
  }
  return res.best_move;
}

/*
 * EXPERIMENTAL fixed-depth agent (no time control yet, step 7 adds it): isolated -> chambers move,
 * contested -> alpha-beta search of `depth` rounds against the k nearest opponents that can matter
 * within that depth. Cost grows as (3 * 3^k)^depth, so keep depth * (k + 1) small (depth 3 with k = 1).
 */
int choose_minimax_fixed(const State *state, int depth, int k) {
  if (!state || !(state->playern & 1u))
    return 0;
  static Model model;
  static OppSelection sel;
  static EvalContext ctx;
  static SearchResult res;
  model_init(&model, state);
  opp_select(&model, OPP_DEFAULT_K, &sel);
  if (sel.connected == 0) {
    last_mode = MODE_ISOLATED;
    return choose_chambers_edges_parity_move(state);
  }
  last_mode = MODE_CONTESTED;
  eval_context_init(&ctx, &sel);
  int near = opp_within(&sel, 2 * depth + 4); /* farther opponents cannot interact within the horizon */
  ctx.sel_n = k < near ? k : near;
  search_root(&model, &ctx, depth, 1, &res);
  return res.best_move < 0 ? 0 : res.best_move;
}