#ifndef SEARCH_MODEL_H
#define SEARCH_MODEL_H

/*
 * Mutable game model for tree search: make/unmake on ONE board, no copying.
 *
 * Riders are indexed like State.players: 0 is us, 1.. are opponents.
 * Moves are relative: 0 = forward, 1 = left, 2 = right (same as the agents).
 * Cells are occupied when board != 0; this model only writes 0 or 1.
 *
 * Rules mirror engine/G.c state_advance() exactly:
 *   - A rider dies when it enters an occupied cell (trails and living heads).
 *   - Riders entering the same free cell on the same turn all die.
 *   - A dead rider's trail stays on the board.
 *
 * The search moves riders one at a time (us first, then the chosen opponents),
 * while the real game moves everybody at once. The same-cell rule makes the two
 * agree: all moves of one round are made with model_make(), the first with
 * first_in_round = 1, and the result does not depend on the order of the moves.
 * If an opponent moves into the cell we just entered, BOTH riders die.
 *
 * Usage:
 *   model_make(m, 0, move_us, 1);        // first move of a round
 *   model_make(m, 3, move_opp, 0);       // other riders of the same round
 *   ...
 *   model_unmake(m); model_unmake(m);    // strictly LIFO
 *
 * Only living riders may be moved. model_make() on a dead rider does nothing
 * and returns -1; do not call model_unmake() for it.
 */

#include <stddef.h>
#include "../../engine/game.h"

#define MODEL_SIZE 128
#define MODEL_MAX_UNDO 1024  /* moves on the stack at once: plies x riders moved */

typedef struct {
  int cell;               /* row * 128 + column entered by this move */
  short old_row, old_col; /* head before the move */
  short round_start_prev; /* Model.round_start before this move */
  unsigned char player, old_dir;
  unsigned char entered_free; /* 1 if the cell was free and we wrote it */
  signed char killed_other;   /* rider killed by a same-cell clash, or -1 */
} ModelUndo;

typedef struct {
  unsigned char board[MODEL_SIZE][MODEL_SIZE];
  unsigned char alive[MAX_P];
  short row[MAX_P], col[MAX_P];
  unsigned char dir[MAX_P]; /* 0 south, 1 west, 2 north, 3 east */
  int n;                    /* rider slots in use (highest index + 1) */
  int undo_n;
  int round_start;          /* index in undo[] of the first move of this round */
  ModelUndo undo[MODEL_MAX_UNDO];
} Model;

static const signed char MODEL_DROW[4] = {1, 0, -1, 0};
static const signed char MODEL_DCOL[4] = {0, -1, 0, 1};
static const signed char MODEL_TURN[3] = {0, -1, 1};

static inline void model_init(Model *m, const State *s) {
  for (int r = 0; r < MODEL_SIZE; r++)
    for (int c = 0; c < MODEL_SIZE; c++)
      m->board[r][c] = s->board[r][c] != 0;
  m->n = 0;
  for (int i = 0; i < MAX_P; i++) {
    unsigned packed = s->players[i];
    m->alive[i] = (s->playern >> i) & 1u;
    m->row[i] = packed & 127;
    m->col[i] = (packed >> 8) & 127;
    m->dir[i] = (packed >> 16) & 3;
    if (m->alive[i]) {
      m->n = i + 1;
      m->board[m->row[i]][m->col[i]] = 1; /* heads are occupied */
    }
  }
  m->undo_n = 0;
  m->round_start = 0;
}

static inline int model_alive(const Model *m, int p) { return m->alive[p]; }

static inline int model_alive_count(const Model *m) {
  int count = 0;
  for (int i = 0; i < m->n; i++)
    count += m->alive[i];
  return count;
}

/* Is the cell rider p would enter with this move free? */
static inline int model_move_is_free(const Model *m, int p, int move) {
  int d = (m->dir[p] + MODEL_TURN[move] + 4) & 3;
  int r = (m->row[p] + MODEL_DROW[d]) & 127;
  int c = (m->col[p] + MODEL_DCOL[d]) & 127;
  return m->board[r][c] == 0;
}

/*
 * Move rider p. Returns 1 if it survives the move (so far: a later rider of the
 * same round may still enter the same cell and kill it), 0 if it died, -1 if p
 * was already dead (nothing done).
 */
static inline int model_make(Model *m, int p, int move, int first_in_round) {
  if (!m->alive[p])
    return -1;

  ModelUndo *u = &m->undo[m->undo_n];
  u->round_start_prev = (short)m->round_start;
  if (first_in_round)
    m->round_start = m->undo_n;

  int d = (m->dir[p] + MODEL_TURN[move] + 4) & 3;
  int r = (m->row[p] + MODEL_DROW[d]) & 127;
  int c = (m->col[p] + MODEL_DCOL[d]) & 127;
  int cell = r * MODEL_SIZE + c;

  u->cell = cell;
  u->old_row = m->row[p];
  u->old_col = m->col[p];
  u->old_dir = m->dir[p];
  u->player = (unsigned char)p;
  u->killed_other = -1;

  int survived = 1;
  if (m->board[r][c]) {
    survived = 0;
    u->entered_free = 0;
    /* Did a rider enter this free cell earlier in this round? Then it dies too. */
    for (int i = m->round_start; i < m->undo_n; i++) {
      const ModelUndo *e = &m->undo[i];
      if (e->entered_free && e->cell == cell && m->alive[e->player]) {
        m->alive[e->player] = 0;
        u->killed_other = (signed char)e->player;
        break;
      }
    }
  } else {
    m->board[r][c] = 1;
    u->entered_free = 1;
  }

  m->row[p] = (short)r;
  m->col[p] = (short)c;
  m->dir[p] = (unsigned char)d;
  if (!survived)
    m->alive[p] = 0;
  m->undo_n++;
  return survived;
}

/* Undo the most recent model_make() that returned >= 0. */
static inline void model_unmake(Model *m) {
  const ModelUndo *u = &m->undo[--m->undo_n];
  int p = u->player;
  if (u->entered_free)
    m->board[u->cell / MODEL_SIZE][u->cell % MODEL_SIZE] = 0;
  if (u->killed_other >= 0)
    m->alive[u->killed_other] = 1;
  m->alive[p] = 1;
  m->row[p] = u->old_row;
  m->col[p] = u->old_col;
  m->dir[p] = u->old_dir;
  m->round_start = u->round_start_prev;
}

#endif