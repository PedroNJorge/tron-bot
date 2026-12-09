#ifndef FILL_H
#define FILL_H

/*
 * Endgame filler: no opponent can reach us any more, so the only goal is to survive as long
 * as possible, i.e. to walk the longest path through our region.
 *
 * Single-player iterative-deepening search over forward/left/right. A line that runs into a
 * dead end after k steps is worth exactly k. A line cut off at the search depth is worth
 * (steps so far) + (cells the chamber/parity estimate says we can still fill), with the free
 * edge count as the tie-break. That is the same estimate the one-move chambers agent uses, but
 * here it is applied after looking several steps ahead, so dead ends and chamber doors that the
 * one-move version cannot see are found.
 *
 * Iterative deepening stops when the time is up, or when no line reaches the depth limit any
 * more (every line ends in a dead end: the result is then the exact longest path).
 * The answer is always that of the last completed depth.
 */

#include <time.h>

#include "../../engine/game.h"
#include "../chambers_edges_parity.h"

#define FILL_EDGE_BITS 20

typedef struct {
  State s;          /* working copy: only we are alive, trails of everyone are on the board */
  double deadline;  /* CLOCK_MONOTONIC seconds */
  int abort;
  long leaves;      /* chamber evaluations in the current iteration */
  long total_leaves;
} Fill;

static inline double fill_clock(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* Value of the best line of `depth` more moves from the current position; `steps` moves were made so far. */
static long fill_value(Fill *F, int steps, int depth) {
  static const int turn[3] = {0, 3, 1}; /* forward, left (-1), right (+1) */
  const ui packed = F->s.players[0];
  const ui row = packed & 127, col = (packed >> 8) & 127;
  const int heading = (int)((packed >> 16) & 3);
  long best = -1;
  int moved = 0;

  for (int mv = 0; mv < 3; mv++) {
    const int dir = (heading + turn[mv]) & 3;
    ui nr, nc;
    move_xy(row, col, (ui)dir, &nr, &nc);
    if (F->s.board[nr][nc])
      continue;
    moved = 1;
    F->s.board[nr][nc] = 1;
    F->s.players[0] = nr | (nc << 8) | ((ui)dir << 16);
    long v;
    if (depth <= 1) {
      if (F->deadline > 0 && fill_clock() >= F->deadline)
        F->abort = 1;
      if (F->abort) {
        v = 0;
      } else {
        int edges = 0;
        const int cells = chambers_edges_parity_score(&F->s, &edges);
        F->leaves++;
        F->total_leaves++;
        if (edges >= (1 << FILL_EDGE_BITS))
          edges = (1 << FILL_EDGE_BITS) - 1;
        v = ((long)(steps + 1 + cells) << FILL_EDGE_BITS) | edges;
      }
    } else {
      v = fill_value(F, steps + 1, depth - 1);
    }
    F->s.board[nr][nc] = 0;
    F->s.players[0] = packed;
    if (F->abort)
      return 0;
    if (v > best)
      best = v;
  }
  if (!moved)
    return (long)steps << FILL_EDGE_BITS; /* dead end: exactly `steps` */
  return best;
}

typedef struct {
  int move;      /* 0 forward, 1 left, 2 right; 0 if no legal move */
  int depth;     /* deepest completed depth */
  int exact;     /* 1 if every line ended in a dead end: the move is optimal */
  long leaves;   /* chamber evaluations in total */
} FillResult;

/* Best move for player 0 of `state`, assuming no opponent can reach us. budget_ms is wall-clock time. */
static inline void fill_choose(const State *state, double budget_ms, int max_depth, FillResult *out) {
  static Fill F; /* too large for the stack */
  static const int turn[3] = {0, 3, 1};
  F.s = *state;
  F.s.playern = 1u; /* nothing else can interact with us */
  F.abort = 0;
  F.total_leaves = 0;
  F.deadline = fill_clock() + budget_ms * 1e-3;
  out->move = 0;
  out->depth = 0;
  out->exact = 0;

  const ui packed = F.s.players[0];
  const ui row = packed & 127, col = (packed >> 8) & 127;
  const int heading = (int)((packed >> 16) & 3);
  int legal[3], nlegal = 0;
  for (int mv = 0; mv < 3; mv++) {
    ui nr, nc;
    move_xy(row, col, (ui)((heading + turn[mv]) & 3), &nr, &nc);
    if (!F.s.board[nr][nc])
      legal[nlegal++] = mv;
  }
  if (nlegal == 0)
    return;
  out->move = legal[0];
  if (nlegal == 1) { /* forced */
    out->exact = 1;
    return;
  }

  for (int depth = 1; depth <= max_depth; depth++) {
    long best = -1;
    int best_move = legal[0];
    F.leaves = 0;
    for (int i = 0; i < nlegal; i++) {
      const int mv = legal[i];
      const int dir = (heading + turn[mv]) & 3;
      ui nr, nc;
      move_xy(row, col, (ui)dir, &nr, &nc);
      F.s.board[nr][nc] = 1;
      F.s.players[0] = nr | (nc << 8) | ((ui)dir << 16);
      long v;
      if (depth == 1) {
        if (F.deadline > 0 && fill_clock() >= F.deadline)
          F.abort = 1;
        if (F.abort) {
          v = 0;
        } else {
          int edges = 0;
          const int cells = chambers_edges_parity_score(&F.s, &edges);
          F.leaves++;
          F.total_leaves++;
          if (edges >= (1 << FILL_EDGE_BITS))
            edges = (1 << FILL_EDGE_BITS) - 1;
          v = ((long)(1 + cells) << FILL_EDGE_BITS) | edges;
        }
      } else {
        v = fill_value(&F, 1, depth - 1);
      }
      F.s.board[nr][nc] = 0;
      F.s.players[0] = packed;
      if (F.abort)
        break;
      if (v > best) { /* strictly better: ties keep the earlier move (forward first) */
        best = v;
        best_move = mv;
      }
    }
    if (F.abort)
      break;
    out->move = best_move;
    out->depth = depth;
    if (F.leaves == 0) { /* every line ended in a dead end before the depth limit: exact */
      out->exact = 1;
      break;
    }
  }
  out->leaves = F.total_leaves;
}

#endif