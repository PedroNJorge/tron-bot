#ifndef OPPONENTS_H
#define OPPONENTS_H

/*
 * Opponent selection for the search: which 1-3 opponents are modelled as
 * adversaries (moving in the tree). All other living opponents stay frozen in the
 * tree; they are still counted by the evaluation (Voronoi), see step 4.
 *
 * "Nearest" means PATH distance from our head to the opponent's head through free
 * cells (BFS on the torus), not straight-line distance. A rider behind a long wall
 * is not near, and a rider we cannot reach at all is never selected. Walls only
 * ever grow, so a rider that is unreachable now can never interact with us again.
 *
 * Distance 1 = heads adjacent, 2 = both can enter the same cell next turn.
 * Ties are broken by rider index, so the selection is deterministic.
 *
 * The selection is computed once at the root and kept fixed for the whole
 * iterative-deepening search, so every depth searches the same game tree shape.
 */

#include <string.h>

#include "search_model.h"

#define OPP_DEFAULT_K 3

typedef struct {
  int count;            /* selected opponents, nearest first (<= max_k) */
  int player[MAX_P];    /* their rider indices */
  int dist[MAX_P];      /* their path distances */
  int living;           /* living opponents */
  int connected;        /* living opponents we can reach through free cells */
} OppSelection;

/* How many of the selected opponents are within `horizon` steps (selection is sorted). */
static inline int opp_within(const OppSelection *sel, int horizon) {
  int n = 0;
  while (n < sel->count && sel->dist[n] <= horizon)
    n++;
  return n;
}

static inline void opp_select(const Model *m, int max_k, OppSelection *out) {
  short dist[MODEL_SIZE * MODEL_SIZE];
  int queue[MODEL_SIZE * MODEL_SIZE];

  out->count = out->living = out->connected = 0;
  if (!m->alive[0])
    return;

  /* BFS over free cells, starting from our (occupied) head. */
  memset(dist, 0xFF, sizeof dist); /* -1 = not reached */
  int start = m->row[0] * MODEL_SIZE + m->col[0];
  int head = 0, tail = 0;
  dist[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    int cell = queue[head++];
    int r = cell / MODEL_SIZE, c = cell % MODEL_SIZE;
    for (int d = 0; d < 4; d++) {
      int nr = (r + MODEL_DROW[d]) & 127, nc = (c + MODEL_DCOL[d]) & 127;
      if (m->board[nr][nc])
        continue;
      int next = nr * MODEL_SIZE + nc;
      if (dist[next] >= 0)
        continue;
      dist[next] = (short)(dist[cell] + 1);
      queue[tail++] = next;
    }
  }

  /* An opponent's distance is one step more than its nearest reached neighbour cell.
     Our own head counts as reached (distance 0), so adjacent heads give distance 1. */
  int cand_player[MAX_P], cand_dist[MAX_P], n = 0;
  for (int i = 1; i < m->n; i++) {
    if (!m->alive[i])
      continue;
    out->living++;
    int best = -1;
    for (int d = 0; d < 4; d++) {
      int nr = (m->row[i] + MODEL_DROW[d]) & 127, nc = (m->col[i] + MODEL_DCOL[d]) & 127;
      int v = dist[nr * MODEL_SIZE + nc];
      if (v >= 0 && (best < 0 || v + 1 < best))
        best = v + 1;
    }
    if (best < 0)
      continue; /* unreachable: can never interact with us */
    /* insertion sort by (distance, index); indices arrive in increasing order */
    int pos = n++;
    while (pos > 0 && cand_dist[pos - 1] > best) {
      cand_dist[pos] = cand_dist[pos - 1];
      cand_player[pos] = cand_player[pos - 1];
      pos--;
    }
    cand_dist[pos] = best;
    cand_player[pos] = i;
  }
  out->connected = n;
  out->count = n < max_k ? n : max_k;
  for (int k = 0; k < out->count; k++) {
    out->player[k] = cand_player[k];
    out->dist[k] = cand_dist[k];
  }
}

#endif
