#ifndef SEARCH_H
#define SEARCH_H

/*
 * Depth-limited minimax with alpha-beta pruning ("paranoid" free-for-all search).
 *
 * One ROUND = we move first (max node), then each modelled opponent moves in turn
 * (min nodes): every modelled opponent picks the reply that is worst for our
 * evaluation, and sees our move before choosing (project spec, page 4). Opponents
 * that are not modelled stay frozen. depth = number of complete rounds searched;
 * after the last round the position is scored by eval_leaf().
 *
 * Moves are forward/left/right (0/1/2).
 *   Us:        only moves into free cells (any other move is suicide). With no free
 *              cell we die in this round: score -EVAL_MATE + round.
 *   Opponents: moves into free cells, plus the move into the cell we have just entered.
 *              That is the same-cell clash of the real game: both riders die, so for
 *              us it scores as our death. This is conservative on purpose (any cell an
 *              opponent can reach next turn looks deadly), the usual paranoid reading.
 *              An opponent with no move at all dies (a forced move into a wall).
 *
 * Scores and mate distances count rounds: dying in round r scores -EVAL_MATE + r,
 * winning (all opponents dead) +EVAL_MATE - r.
 *
 * Move ordering (does not change the result, only the speed):
 *   us         free neighbours of the target cell, most first
 *   opponents  distance from the target cell to our head, nearest first
 * prune = 0 searches the full tree without pruning; the tests use it as a reference.
 */

#include <time.h>

#include "evaluate.h"

#define SEARCH_INF (1 << 29)
#define SEARCH_NONE (-SEARCH_INF - 1) /* "no such move" in SearchResult.move_value */

typedef struct {
  Model *m;
  const EvalContext *ctx;
  int depth;
  int prune;
  long nodes, leaves;
  double deadline; /* CLOCK_MONOTONIC seconds; 0 = no time limit */
  int abort;       /* set when the deadline passed: every node returns at once and the values are garbage */
} Search;

typedef struct {
  int best_move;       /* 0 forward, 1 left, 2 right, -1 if no legal move */
  int value;           /* value of the best move */
  int move_value[3];   /* per root move; exact without pruning, with pruning exact only for the best move */
  int complete_moves;  /* root moves fully searched (3 or fewer; fewer only if the deadline cut the search) */
  long nodes, leaves;
} SearchResult;

typedef struct {
  int move, key;
} SearchCand;

static inline double search_clock(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

#define SEARCH_CHECK_MASK 15 /* look at the clock every 16 nodes (a leaf costs 20-200 us) */

static inline int search_tor(int a, int b) {
  int d = (a - b) & 127;
  return d < 128 - d ? d : 128 - d;
}

static inline void search_insert(SearchCand *c, int *n, int move, int key, int descending) {
  int pos = (*n)++;
  while (pos > 0 && (descending ? c[pos - 1].key < key : c[pos - 1].key > key)) {
    c[pos] = c[pos - 1];
    pos--;
  }
  c[pos].move = move;
  c[pos].key = key;
}

/* Our moves into free cells, best-looking first. */
static inline int search_gen_us(const Model *m, SearchCand *c) {
  int n = 0;
  for (int move = 0; move < 3; move++) {
    const int d = (m->dir[0] + MODEL_TURN[move] + 4) & 3;
    const int r = (m->row[0] + MODEL_DROW[d]) & 127, col = (m->col[0] + MODEL_DCOL[d]) & 127;
    if (m->board[r][col])
      continue;
    int free_nb = 0;
    for (int k = 0; k < 4; k++)
      free_nb += m->board[(r + MODEL_DROW[k]) & 127][(col + MODEL_DCOL[k]) & 127] == 0;
    search_insert(c, &n, move, free_nb, 1);
  }
  return n;
}

/* Opponent p's moves: into free cells, or into our head cell (same-cell clash). Nearest to us first. */
static inline int search_gen_opp(const Model *m, int p, SearchCand *c) {
  const int hr = m->row[0], hc = m->col[0];
  int n = 0;
  for (int move = 0; move < 3; move++) {
    const int d = (m->dir[p] + MODEL_TURN[move] + 4) & 3;
    const int r = (m->row[p] + MODEL_DROW[d]) & 127, col = (m->col[p] + MODEL_DCOL[d]) & 127;
    if (m->board[r][col] && !(r == hr && col == hc))
      continue;
    search_insert(c, &n, move, search_tor(r, hr) + search_tor(col, hc), 0);
  }
  return n;
}

static int search_node(Search *S, int round, int slot, int alpha, int beta);

/* After a move: decided positions end the line, otherwise continue with the next rider. */
static inline int search_descend(Search *S, int round, int slot, int alpha, int beta) {
  int score;
  if (eval_terminal(S->m, round, &score))
    return score;
  return search_node(S, round, slot + 1, alpha, beta);
}

static int search_node(Search *S, int round, int slot, int alpha, int beta) {
  Model *m = S->m;
  const EvalContext *ctx = S->ctx;
  if (S->abort)
    return 0;
  if (S->deadline > 0 && (S->nodes & SEARCH_CHECK_MASK) == 0 && search_clock() >= S->deadline) {
    S->abort = 1;
    return 0;
  }
  S->nodes++;

  if (slot > ctx->sel_n) { /* every modelled rider has moved: the round is complete */
    if (round >= S->depth) {
      S->leaves++;
      return eval_leaf(m, ctx, round);
    }
    round++;
    slot = 0;
  }

  SearchCand cand[3];
  if (slot == 0) { /* our move: maximise */
    const int n = search_gen_us(m, cand);
    if (n == 0)
      return -EVAL_MATE + round; /* no free cell: we die in this round */
    int best = -SEARCH_INF;
    for (int i = 0; i < n; i++) {
      model_make(m, 0, cand[i].move, 1);
      const int v = search_descend(S, round, 0, alpha, beta);
      model_unmake(m);
      if (S->abort)
        return 0;
      if (v > best)
        best = v;
      if (best > alpha)
        alpha = best;
      if (S->prune && alpha >= beta)
        break;
    }
    return best;
  }

  const int p = ctx->sel[slot - 1]; /* a modelled opponent: minimise */
  if (!m->alive[p])
    return search_node(S, round, slot + 1, alpha, beta);
  int n = search_gen_opp(m, p, cand);
  if (n == 0) { /* boxed in: its only "move" is into a wall, so it dies */
    cand[0].move = 0;
    n = 1;
  }
  int best = SEARCH_INF;
  for (int i = 0; i < n; i++) {
    model_make(m, p, cand[i].move, 0);
    const int v = search_descend(S, round, slot, alpha, beta);
    model_unmake(m);
    if (S->abort)
      return 0;
    if (v < best)
      best = v;
    if (best < beta)
      beta = best;
    if (S->prune && alpha >= beta)
      break;
  }
  return best;
}

/*
 * One root search of `depth` rounds. The model is restored before returning.
 *   first_move  root move to search first (the previous iteration's best), or -1.
 *               With it first, alpha-beta prunes far more of the remaining root moves.
 *   deadline    CLOCK_MONOTONIC seconds, 0 = no limit.
 * Returns 0 when the search completed. Returns 1 when the deadline cut it short; then
 * res->complete_moves says how many root moves were fully searched. If it is >= 1 the first
 * one is the full-depth value of first_move and best_move is the best of those completed
 * (a later move only replaces it when strictly better at the same depth, so it is sound to use).
 */
static inline int search_root_ex(Model *m, const EvalContext *ctx, int depth, int prune, int first_move,
                                 double deadline, SearchResult *res) {
  Search S = {m, ctx, depth, prune, 0, 0, deadline, 0};
  res->best_move = -1;
  res->value = -SEARCH_INF;
  res->complete_moves = 0;
  for (int i = 0; i < 3; i++)
    res->move_value[i] = SEARCH_NONE;

  SearchCand cand[3];
  int n = search_gen_us(m, cand);
  if (n == 0 || depth <= 0) {
    res->value = -EVAL_MATE + 1; /* no free cell: dead in round 1 */
    res->nodes = res->leaves = 0;
    if (n > 0) { /* depth 0: just pick the best-looking move */
      res->best_move = cand[0].move;
      res->value = 0;
    }
    return 0;
  }
  for (int i = 1; i < n && first_move >= 0; i++) /* rotate first_move to the front, keep the rest in order */
    if (cand[i].move == first_move) {
      const SearchCand c = cand[i];
      for (int j = i; j > 0; j--)
        cand[j] = cand[j - 1];
      cand[0] = c;
      break;
    }

  int alpha = -SEARCH_INF;
  for (int i = 0; i < n; i++) {
    model_make(m, 0, cand[i].move, 1);
    const int v = search_descend(&S, 1, 0, alpha, SEARCH_INF);
    model_unmake(m);
    if (S.abort)
      break; /* v is garbage */
    res->complete_moves++;
    res->move_value[cand[i].move] = v;
    if (v > res->value) { /* strictly better: ties keep the earlier (better ordered) move */
      res->value = v;
      res->best_move = cand[i].move;
    }
    if (v > alpha)
      alpha = v;
  }
  res->nodes = S.nodes;
  res->leaves = S.leaves;
  return S.abort;
}

static inline void search_root(Model *m, const EvalContext *ctx, int depth, int prune, SearchResult *res) {
  search_root_ex(m, ctx, depth, prune, -1, 0, res);
}

/*
 * Iterative deepening: depths 1, 2, 3 ... until the deadline (or max_depth, or a decided game).
 * Always keeps the answer of the last completed depth; the interrupted depth only contributes
 * when its first (previous best) move was fully searched, see search_root_ex.
 *   out->best_move  -1 if depth 1 itself did not finish (the caller then uses its fallback) or no legal move
 *   out->depth      deepest depth completed (0 = none)
 *   out->nodes      summed over all iterations
 */
typedef struct {
  int best_move, value, depth, partial; /* partial = answer improved by the interrupted iteration */
  long nodes, leaves;
} IterResult;

static inline void search_iterative(Model *m, const EvalContext *ctx, double deadline, int max_depth, IterResult *out) {
  static SearchResult res; /* SearchResult is small, static keeps the frame light anyway */
  out->best_move = -1;
  out->value = -SEARCH_INF;
  out->depth = 0;
  out->partial = 0;
  out->nodes = out->leaves = 0;
  for (int depth = 1; depth <= max_depth; depth++) {
    const int aborted = search_root_ex(m, ctx, depth, 1, out->best_move, deadline, &res);
    out->nodes += res.nodes;
    out->leaves += res.leaves;
    if (!aborted) {
      out->best_move = res.best_move;
      out->value = res.value;
      out->depth = depth;
      out->partial = 0;
      if (res.best_move < 0 || res.value >= EVAL_MATE - 1000 || res.value <= -EVAL_MATE + 1000)
        break; /* no legal move, or the game is decided within the horizon: deeper cannot change it */
    } else {
      if (res.complete_moves >= 1 && out->best_move >= 0 && res.best_move != out->best_move) {
        out->best_move = res.best_move;
        out->value = res.value;
        out->partial = 1;
      } else if (res.complete_moves >= 1 && out->best_move < 0) {
        out->best_move = res.best_move; /* depth 1 cut short, but one move finished: better than nothing */
        out->partial = 1;
      }
      break;
    }
  }
}

#endif