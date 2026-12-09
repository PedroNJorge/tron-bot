#ifndef EVAL_CORE_H
#define EVAL_CORE_H

/*
 * Fast evaluation core for the search leaves.
 *
 * ONE breadth-first pass, started from the heads of all living riders at once,
 * gives the Voronoi territory of every rider. Its cost does not depend on the
 * number of riders (engine/utils.c voronoi() runs one full BFS per rider: 5.3 ms
 * with 17 riders; this pass is a small fraction of a millisecond).
 *
 *   terr[p]  free cells rider p reaches strictly before every other rider
 *   tied     free cells reached at the same distance by two or more riders
 *   contact  1 if the region of some rider touches the region of another
 *
 * Also from the same pass, at no extra cost:
 *   contact_dist  path distance between our head and the nearest opponent head, read off the
 *                 first level at which our region touches another one (EVAL_INF if they never
 *                 touch within max_level; exact whenever ceil(distance / 2) <= max_level)
 *   near_us       free cells we own strictly within EVAL_OPEN_R steps of our head: how open the
 *                 space right around us is (a corridor or a dead end gives a small number)
 *
 * Optional second pass from our head alone (EVAL_WANT_REACH):
 *   reach     free cells we can reach at all, ignoring the others (flood fill)
 *   dist_opp  path distance to each living opponent's head, -1 if unreachable
 *   nearest   smallest of those, EVAL_INF if none
 * When contact == 0 the flood fill adds nothing (reach == terr[0]); callers may skip it.
 *
 * max_level > 0 stops the territory pass after that many steps: only cells within
 * max_level of some rider are counted. Cheaper in open positions and it keeps the
 * evaluation local to the fight.
 *
 * Nothing is cleared between calls: cells carry a generation tag, so a call only
 * touches the cells it visits. Not thread-safe (static work arrays).
 *
 * Territory semantics are identical to utils.c voronoi(): equal distance = tied,
 * nobody's. Occupied cells (trails and heads) are never counted.
 */

#include <stdint.h>
#include <string.h>

#include "search_model.h"

#define EVAL_CELLS (MODEL_SIZE * MODEL_SIZE)
#define EVAL_TIE 255
#define EVAL_INF 0x3fffffff

#define EVAL_OPEN_R 5     /* radius used for near_us */
#define EVAL_WANT_REACH 1 /* also compute reach, dist_opp and nearest */

typedef struct {
  int terr[MAX_P];
  int tied;
  int contact;
  int contact_dist;
  int near_us;
  int levels;           /* BFS levels expanded by the territory pass */
  int reach;            /* -1 unless EVAL_WANT_REACH */
  int dist_opp[MAX_P];  /* -1 unreachable or not requested */
  int nearest;
} EvalOut;

static uint32_t eval_mark[EVAL_CELLS]; /* generation tag + level of the last visit */
static uint8_t eval_owner[EVAL_CELLS];
static uint16_t eval_queue[EVAL_CELLS];
static uint32_t eval_tag = 1;      /* every mark below the current base means "unvisited" */
static uint32_t eval_last_base = 0; /* tags [base, end) belong to the last territory pass, */
static uint32_t eval_last_end = 0;  /* see eval_cell_owner() */

/* Test hook: pretend the tag counter is already this far (to exercise wrap-around). */
static inline void eval_debug_set_tag(uint32_t tag) { eval_tag = tag; }

/* Make sure one more call (at most EVAL_CELLS + 1 levels) cannot overflow the tag. */
static inline void eval_prepare_tag(void) {
  if (eval_tag > 0xFFFF0000u) {
    memset(eval_mark, 0, sizeof eval_mark);
    eval_tag = 1;
  }
}

/* Neighbours of a flat cell index on the torus. */
#define EVAL_UP(c) ((uint16_t)(((c) - MODEL_SIZE) & (EVAL_CELLS - 1)))
#define EVAL_DOWN(c) ((uint16_t)(((c) + MODEL_SIZE) & (EVAL_CELLS - 1)))
#define EVAL_LEFT(c) ((uint16_t)(((c) & ~(MODEL_SIZE - 1)) | (((c) - 1) & (MODEL_SIZE - 1))))
#define EVAL_RIGHT(c) ((uint16_t)(((c) & ~(MODEL_SIZE - 1)) | (((c) + 1) & (MODEL_SIZE - 1))))

/* Owner of a free cell after the last eval_territory() pass: rider index, EVAL_TIE, or -1 if not reached.
   Valid only until the next pass of any kind (eval_reach() and eval_core() reuse the marks). */
static inline int eval_cell_owner(int cell) {
  uint32_t mk = eval_mark[cell];
  return (mk >= eval_last_base && mk < eval_last_end) ? eval_owner[cell] : -1;
}

static inline void eval_territory(const Model *m, int max_level, EvalOut *out) {
  const uint8_t *board = &m->board[0][0];
  eval_prepare_tag();
  const uint32_t base = eval_tag;

  memset(out->terr, 0, sizeof out->terr);
  out->tied = out->contact = out->levels = out->near_us = 0;
  out->contact_dist = EVAL_INF;

  int tail = 0;
  for (int p = 0; p < m->n; p++) {
    if (!m->alive[p])
      continue;
    int cell = m->row[p] * MODEL_SIZE + m->col[p];
    eval_mark[cell] = base; /* level 0 */
    eval_owner[cell] = (uint8_t)p;
    eval_queue[tail++] = (uint16_t)cell;
  }
  const int heads = tail;

  /* Adjacent heads never meet through a free cell, so spot them here: distance 1. */
  int contact_dist = EVAL_INF;
  if (m->alive[0])
    for (int i = 1; i < m->n; i++) {
      if (!m->alive[i])
        continue;
      const int dr = (m->row[i] - m->row[0]) & 127, dc = (m->col[i] - m->col[0]) & 127;
      if ((dr == 0 && (dc == 1 || dc == 127)) || (dc == 0 && (dr == 1 || dr == 127)))
        contact_dist = 1;
    }
  int open_end = -1; /* queue index after the cells claimed within EVAL_OPEN_R steps */

  int head = 0, level = 0, contact = 0;
  while (head < tail) {
    if (max_level > 0 && level >= max_level)
      break;
    level++;
    const uint32_t tag = base + (uint32_t)level; /* cells claimed in this level carry it */
    const int end = tail;
    for (; head < end; head++) {
      const int c = eval_queue[head];
      const uint8_t o = eval_owner[c];
      const uint16_t nb[4] = {EVAL_UP(c), EVAL_DOWN(c), EVAL_LEFT(c), EVAL_RIGHT(c)};
      for (int k = 0; k < 4; k++) {
        const int n = nb[k];
        if (board[n])
          continue;
        const uint32_t mk = eval_mark[n];
        if (mk < base) { /* first arrival */
          eval_mark[n] = tag;
          eval_owner[n] = o;
          eval_queue[tail++] = (uint16_t)n;
        } else if (eval_owner[n] != o) { /* reached before, or at this very level, by someone else */
          contact = 1;
          if (o == 0 || eval_owner[n] == 0) { /* our region meets another: path = steps to c + 1 + steps to n */
            const int d = level + (int)(mk - base);
            if (d < contact_dist)
              contact_dist = d;
          }
          if (mk == tag)
            eval_owner[n] = EVAL_TIE; /* equal arrival time: nobody's */
        }
      }
    }
    if (level == EVAL_OPEN_R)
      open_end = tail;
  }
  if (open_end < 0)
    open_end = tail; /* fewer levels than EVAL_OPEN_R (or capped lower) */

  for (int i = heads; i < open_end; i++)
    out->near_us += eval_owner[eval_queue[i]] == 0;
  for (int i = heads; i < tail; i++) {
    const uint8_t o = eval_owner[eval_queue[i]];
    if (o == EVAL_TIE)
      out->tied++;
    else
      out->terr[o]++;
  }
  out->contact = contact;
  out->contact_dist = contact_dist;
  out->levels = level;
  eval_last_base = base;
  eval_tag = eval_last_end = base + (uint32_t)level + 1;
}

/* Flood fill from our head alone: reach, and the path distance to every living opponent. */
static inline void eval_reach(const Model *m, EvalOut *out) {
  const uint8_t *board = &m->board[0][0];
  eval_prepare_tag();
  const uint32_t base = eval_tag;

  out->reach = -1;
  out->nearest = EVAL_INF;
  for (int p = 0; p < MAX_P; p++)
    out->dist_opp[p] = -1;
  if (!m->alive[0])
    return;

  int tail = 0, head = 0, level = 0;
  const int start = m->row[0] * MODEL_SIZE + m->col[0];
  eval_mark[start] = base;
  eval_queue[tail++] = (uint16_t)start;
  while (head < tail) {
    level++;
    const uint32_t tag = base + (uint32_t)level;
    const int end = tail;
    for (; head < end; head++) {
      const int c = eval_queue[head];
      const uint16_t nb[4] = {EVAL_UP(c), EVAL_DOWN(c), EVAL_LEFT(c), EVAL_RIGHT(c)};
      for (int k = 0; k < 4; k++) {
        const int n = nb[k];
        if (board[n] || eval_mark[n] >= base)
          continue;
        eval_mark[n] = tag;
        eval_queue[tail++] = (uint16_t)n;
      }
    }
  }
  out->reach = tail - 1; /* the head itself is not a free cell */

  /* An opponent is one step further than its nearest reached neighbour cell (our own head counts as 0). */
  for (int i = 1; i < m->n; i++) {
    if (!m->alive[i])
      continue;
    const int c = m->row[i] * MODEL_SIZE + m->col[i];
    const uint16_t nb[4] = {EVAL_UP(c), EVAL_DOWN(c), EVAL_LEFT(c), EVAL_RIGHT(c)};
    int best = -1;
    for (int k = 0; k < 4; k++) {
      const uint32_t mk = eval_mark[nb[k]];
      if (mk >= base) {
        const int d = (int)(mk - base) + 1;
        if (best < 0 || d < best)
          best = d;
      }
    }
    out->dist_opp[i] = best;
    if (best >= 0 && best < out->nearest)
      out->nearest = best;
  }
  eval_tag = base + (uint32_t)level + 1;
}

static inline void eval_core(const Model *m, int flags, int max_level, EvalOut *out) {
  eval_territory(m, max_level, out);
  out->reach = -1;
  out->nearest = EVAL_INF;
  for (int p = 0; p < MAX_P; p++)
    out->dist_opp[p] = -1;
  if (flags & EVAL_WANT_REACH)
    eval_reach(m, out);
}

#endif