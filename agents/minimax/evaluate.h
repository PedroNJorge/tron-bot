#ifndef EVALUATE_H
#define EVALUATE_H

/*
 * Position evaluation for the search leaves, from OUR point of view (higher is better).
 *
 * Scores are integers in 1/16 of a cell, so one cell of territory is worth 16.
 *
 * Terminal scores (exact, not heuristic):
 *   we are dead                    -EVAL_MATE + ply   (dying later is better than dying sooner)
 *   we have no legal move left     -EVAL_MATE + ply + 1  (certain death next round)
 *   every opponent is dead         +EVAL_MATE - ply   (winning sooner is better)
 *
 * Heuristic terms, summed. Each can be switched off by setting its weight to 0 (ablations):
 *   terr   16 * (our Voronoi cells - the Voronoi cells of the modelled opponents)
 *          Opponents that are not modelled (far, frozen in the tree) still take cells from us
 *          in the Voronoi pass, but their own cells are not subtracted.
 *   reach  2 * free cells we can reach at all (flood fill). Only run when our region touches
 *          another one; otherwise it equals our territory.
 *   dist   shapes the distance to the nearest opponent: when we are ahead in territory, closing
 *          in is rewarded (cut them off); when we are behind, keeping away is rewarded.
 *   risk   -120 for each legal move into a cell an opponent can enter next turn (a head-on
 *          clash kills both riders). Covers what the search horizon cannot see.
 *   open   penalty for a small number of cells we own within EVAL_OPEN_R steps of our head:
 *          a corridor or a dead end that one opponent move can seal (bottleneck access).
 *          This is a cheap local proxy; true articulation points cost too much per leaf.
 *
 * The weights are hand-set starting values to be tuned by the experiments of step 9.
 */

#include "eval_core.h"
#include "opponents.h"

#define EVAL_MATE 1000000

typedef struct {
  int terr;         /* per cell of territory difference                          */
  int reach;        /* per reachable cell; 0 also skips the flood-fill pass      */
  int dist;         /* strength of the distance term                             */
  int dist_range;   /* distances >= this are "far" and neutral                   */
  int dist_scale;   /* territory difference at which the term saturates          */
  int risk;         /* per risky legal move                                      */
  int open;         /* per missing cell below open_full                          */
  int open_full;    /* cells within EVAL_OPEN_R considered fully open            */
} EvalWeights;

typedef struct {
  EvalWeights w;
  int sel_n;          /* opponents modelled as adversaries (their territory is subtracted) */
  int sel[MAX_P];
  int cap;            /* territory level cap, 0 = none */
} EvalContext;

static inline EvalWeights eval_default_weights(void) {
  EvalWeights w = {16, 2, 8, 14, 8, 120, 3, 50};
  return w;
}

/* Territory level cap from the root distance to the nearest opponent: contact must be visible. */
static inline int eval_choose_cap(int nearest) {
  if (nearest >= EVAL_INF || nearest <= 0)
    return 24;
  int cap = nearest / 2 + 10;
  return cap < 16 ? 16 : (cap > 64 ? 64 : cap);
}

/* Build the context at the root from the opponent selection (see opponents.h). */
static inline void eval_context_init(EvalContext *ctx, const OppSelection *sel) {
  ctx->w = eval_default_weights();
  ctx->sel_n = sel->count;
  for (int i = 0; i < sel->count; i++)
    ctx->sel[i] = sel->player[i];
  ctx->cap = eval_choose_cap(sel->count ? sel->dist[0] : EVAL_INF);
}

/* Terminal test. Returns 1 and sets *score if the game is decided for us. */
static inline int eval_terminal(const Model *m, int ply, int *score) {
  if (!m->alive[0]) {
    *score = -EVAL_MATE + ply;
    return 1;
  }
  for (int i = 1; i < m->n; i++)
    if (m->alive[i])
      return 0;
  *score = EVAL_MATE - ply;
  return 1;
}

/*
 * Our legal moves and how many of them step into a cell an opponent can enter next turn.
 * Same rule as opponent_can_reach() in engine/utils.c: an opponent can enter any free cell
 * ahead of it, to its left or to its right.
 */
static inline void eval_moves(const Model *m, int *legal, int *risky) {
  *legal = *risky = 0;
  for (int move = 0; move < 3; move++) {
    const int d = (m->dir[0] + MODEL_TURN[move] + 4) & 3;
    const int r = (m->row[0] + MODEL_DROW[d]) & 127, c = (m->col[0] + MODEL_DCOL[d]) & 127;
    if (m->board[r][c])
      continue;
    (*legal)++;
    int danger = 0;
    for (int i = 1; i < m->n && !danger; i++) {
      if (!m->alive[i])
        continue;
      for (int om = 0; om < 3; om++) {
        const int od = (m->dir[i] + MODEL_TURN[om] + 4) & 3;
        if (((m->row[i] + MODEL_DROW[od]) & 127) == r && ((m->col[i] + MODEL_DCOL[od]) & 127) == c) {
          danger = 1;
          break;
        }
      }
    }
    *risky += danger;
  }
}

/* The distance term alone: positive when ahead and close, or behind and far. Exposed for tests. */
static inline int eval_distance_term(const EvalWeights *w, int diff, int contact_dist) {
  if (w->dist == 0 || contact_dist >= w->dist_range)
    return 0;
  const int closeness = w->dist_range - contact_dist; /* 1 .. dist_range - 1 */
  int s = diff;
  if (s > w->dist_scale)
    s = w->dist_scale;
  if (s < -w->dist_scale)
    s = -w->dist_scale;
  return w->dist * closeness * s / w->dist_scale;
}

/* Score a position after a complete round (us and the modelled opponents have moved). */
static inline int eval_leaf(const Model *m, const EvalContext *ctx, int ply) {
  int score;
  if (eval_terminal(m, ply, &score))
    return score;

  int legal, risky;
  eval_moves(m, &legal, &risky);
  if (legal == 0)
    return -EVAL_MATE + ply + 1;

  const EvalWeights *w = &ctx->w;
  EvalOut out;
  eval_territory(m, ctx->cap, &out);

  int theirs = 0;
  for (int i = 0; i < ctx->sel_n; i++)
    theirs += out.terr[ctx->sel[i]];
  const int diff = out.terr[0] - theirs;
  score = w->terr * diff;

  if (w->reach) {
    int reach = out.terr[0];
    if (out.contact) { /* only then can the flood fill see more than our own territory */
      eval_reach(m, &out);
      reach = out.reach;
    }
    score += w->reach * reach;
  }

  score += eval_distance_term(w, diff, out.contact_dist);
  score -= w->risk * risky;
  if (out.near_us < w->open_full)
    score -= w->open * (w->open_full - out.near_us);
  return score;
}

#endif