/*
 * Tests for agents/minimax/opponents.h (opponent selection by path distance).
 *   1. Hand-made scenarios with known answers (wrap-around, walls, sealed boxes,
 *      adjacency, ties, dead riders, the k limit, an enclosed rider of ours).
 *   2. Thousands of random boards compared with an independent reference that
 *      uses a different algorithm (repeated relaxation instead of BFS) and a
 *      different formulation (opponent heads are passable targets).
 * Build and run with:  make test
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../agents/minimax/opponents.h"

static int failures = 0;
#define CHECK(cond, ...)                                                      \
  do {                                                                        \
    if (!(cond)) {                                                            \
      if (failures < 12) {                                                    \
        printf("FAIL line %d: ", __LINE__);                                   \
        printf(__VA_ARGS__);                                                  \
        printf("\n");                                                         \
      }                                                                       \
      failures++;                                                             \
    }                                                                         \
  } while (0)

static unsigned long long rng_state = 0x9E3779B97F4A7C15ULL;
static unsigned rnd(void) {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return (unsigned)(rng_state >> 11);
}

/* ---- scenario helpers ---- */
static State st;
static Model model;
static OppSelection sel;

static void clear(void) { memset(&st, 0, sizeof st); }

static void put(int i, int r, int c) {
  st.players[i] = (unsigned)r | ((unsigned)c << 8) | (2u << 16);
  st.playern |= 1u << i;
}

static void run(int max_k) {
  model_init(&model, &st);
  opp_select(&model, max_k, &sel);
}

static void expect(const char *name, int count, const int *players, const int *dists) {
  int ok = sel.count == count;
  for (int k = 0; ok && k < count; k++)
    ok = sel.player[k] == players[k] && sel.dist[k] == dists[k];
  CHECK(ok, "%s: got %d selected [%d@%d %d@%d %d@%d], expected %d [%d@%d %d@%d %d@%d]", name, sel.count,
        sel.player[0], sel.dist[0], sel.player[1], sel.dist[1], sel.player[2], sel.dist[2], count,
        count > 0 ? players[0] : -1, count > 0 ? dists[0] : -1, count > 1 ? players[1] : -1,
        count > 1 ? dists[1] : -1, count > 2 ? players[2] : -1, count > 2 ? dists[2] : -1);
}

static void scenarios(void) {
  /* 1. Open board: nearest three, sorted, with wrap-around (opp 3 is 18 away through the edge). */
  clear();
  put(0, 10, 10);
  put(1, 10, 30);   /* 20 east                    */
  put(2, 40, 10);   /* 30 south                   */
  put(3, 10, 120);  /* 18 west through the wrap   */
  put(4, 100, 100); /* far: 38 + 38 = 76          */
  put(5, 11, 12);   /* 3                          */
  run(3);
  expect("open board", 3, (int[]){5, 3, 1}, (int[]){3, 18, 20});
  CHECK(sel.living == 5 && sel.connected == 5, "open board counts living %d connected %d", sel.living, sel.connected);
  run(1);
  expect("open board k=1", 1, (int[]){5}, (int[]){3});
  run(MAX_P);
  CHECK(sel.count == 5, "k larger than the number of opponents returns all five, got %d", sel.count);

  /* 2. Sealed box: opponent 1 is closed in by a ring of trail and can never interact. */
  clear();
  put(0, 10, 10);
  put(1, 60, 60);
  put(2, 10, 50);
  for (int d = -2; d <= 2; d++) {
    st.board[60 + d][58] = st.board[60 + d][62] = 1;
    st.board[58][60 + d] = st.board[62][60 + d] = 1;
  }
  run(3);
  expect("sealed box", 1, (int[]){2}, (int[]){40});
  CHECK(sel.living == 2 && sel.connected == 1, "sealed box counts living %d connected %d", sel.living, sel.connected);

  /* 3. Wall: opponent 1 is 4 cells away in a straight line but behind a wall with one
        gap 50 rows away, so its path distance is 104; opponent 2 is nearer by path. */
  clear();
  put(0, 10, 10);
  put(1, 10, 14);
  put(2, 40, 10);
  for (int r = 0; r < 128; r++)
    if (r != 60)
      st.board[r][12] = 1;
  run(1);
  expect("behind a wall", 1, (int[]){2}, (int[]){30});
  run(2);
  expect("behind a wall k=2", 2, (int[]){2, 1}, (int[]){30, 104});

  /* 4. Adjacent heads are distance 1; two apart is 2. */
  clear();
  put(0, 10, 10);
  put(1, 10, 11);
  put(2, 10, 8);
  run(3);
  expect("adjacent", 2, (int[]){1, 2}, (int[]){1, 2});

  /* 5. Dead riders are ignored (rider 1 is dead: its bit is not set). */
  clear();
  put(0, 10, 10);
  put(2, 10, 14);
  st.board[30][30] = 1; /* leftover trail of the dead rider 1, off the path: no effect on selection */
  run(3);
  expect("dead rider", 1, (int[]){2}, (int[]){4});
  CHECK(sel.living == 1, "dead rider is not counted as living (%d)", sel.living);

  /* 6. Ties are broken by rider index. */
  clear();
  put(0, 50, 50);
  put(1, 50, 55);
  put(2, 55, 50);
  put(3, 45, 50);
  put(4, 50, 45);
  run(3);
  expect("ties", 3, (int[]){1, 2, 3}, (int[]){5, 5, 5});

  /* 7. We are boxed in: nobody can be reached (and we are about to die). */
  clear();
  put(0, 20, 20);
  put(1, 20, 25);
  st.board[19][20] = st.board[21][20] = st.board[20][19] = st.board[20][21] = 1;
  run(3);
  expect("we are enclosed", 0, NULL, NULL);
  CHECK(sel.living == 1 && sel.connected == 0, "enclosed counts living %d connected %d", sel.living, sel.connected);

  /* 8. If we are dead nothing is selected. */
  clear();
  put(1, 20, 25);
  run(3);
  CHECK(sel.count == 0 && sel.living == 0, "dead us: count %d living %d", sel.count, sel.living);

  /* 9. opp_within on a sorted selection. */
  clear();
  put(0, 10, 10);
  put(1, 10, 13);
  put(2, 16, 10);
  put(3, 40, 10);
  run(3);
  CHECK(opp_within(&sel, 2) == 0 && opp_within(&sel, 3) == 1 && opp_within(&sel, 10) == 2 && opp_within(&sel, 99) == 3,
        "opp_within gave %d %d %d %d", opp_within(&sel, 2), opp_within(&sel, 3), opp_within(&sel, 10),
        opp_within(&sel, 99));
}

/* ---- independent reference: relaxation until nothing changes ---- */
#define INF 1000000
static void reference(const Model *m, int ref[MAX_P]) {
  static int d[128][128];
  for (int r = 0; r < 128; r++)
    for (int c = 0; c < 128; c++)
      d[r][c] = INF;
  int hr = m->row[0], hc = m->col[0];
  static unsigned char head[128][128];
  memset(head, 0, sizeof head);
  for (int i = 1; i < m->n; i++)
    if (m->alive[i])
      head[m->row[i]][m->col[i]] = 1;
  d[hr][hc] = 0;
  /* passable = free cells or opponent heads; only our head and free cells are expanded from */
  int changed = 1;
  while (changed) {
    changed = 0;
    for (int r = 0; r < 128; r++)
      for (int c = 0; c < 128; c++) {
        if (d[r][c] >= INF)
          continue;
        int expand = (r == hr && c == hc) || m->board[r][c] == 0;
        if (!expand)
          continue;
        const int dr[4] = {1, 0, -1, 0}, dc[4] = {0, -1, 0, 1};
        for (int k = 0; k < 4; k++) {
          int nr = (r + dr[k] + 128) % 128, nc = (c + dc[k] + 128) % 128;
          if (m->board[nr][nc] && !head[nr][nc])
            continue;
          if (d[nr][nc] > d[r][c] + 1) {
            d[nr][nc] = d[r][c] + 1;
            changed = 1;
          }
        }
      }
  }
  for (int i = 0; i < MAX_P; i++)
    ref[i] = (i >= 1 && i < m->n && m->alive[i] && d[m->row[i]][m->col[i]] < INF) ? d[m->row[i]][m->col[i]] : -1;
}

static void randomized(void) {
  static State s;
  static Model m;
  static OppSelection o;
  long compared = 0, unreachable = 0, longer_than_manhattan = 0;

  for (int t = 0; t < 400; t++) {
    memset(&s, 0, sizeof s);
    int n = 2 + rnd() % 15;
    int density = 5 + rnd() % 45; /* up to 50% trail: many walls, many sealed pockets */
    for (int r = 0; r < 128; r++)
      for (int c = 0; c < 128; c++)
        s.board[r][c] = (int)(rnd() % 100) < density;
    for (int i = 0; i < n; i++) {
      for (;;) {
        int r = rnd() % 128, c = rnd() % 128, clash = 0;
        for (int j = 0; j < i; j++)
          clash |= (int)(s.players[j] & 127) == r && (int)((s.players[j] >> 8) & 127) == c;
        if (clash)
          continue;
        s.players[i] = (unsigned)r | ((unsigned)c << 8) | ((unsigned)(rnd() & 3) << 16);
        s.board[r][c] = 1;
        break;
      }
    }
    s.playern = (1u << n) - 1;
    if (n > 3 && (t & 1))
      s.playern &= ~(1u << (1 + rnd() % (n - 1))); /* a dead rider in half of the cases */

    model_init(&m, &s);
    int ref[MAX_P];
    reference(&m, ref);

    int connected = 0;
    for (int i = 1; i < MAX_P; i++)
      connected += ref[i] >= 0;

    opp_select(&m, MAX_P, &o);
    CHECK(o.count == connected && o.connected == connected, "trial %d: selected %d connected %d, reference %d", t,
          o.count, o.connected, connected);

    int seen[MAX_P] = {0};
    for (int k = 0; k < o.count; k++) {
      int p = o.player[k];
      CHECK(p >= 1 && p < MAX_P && ref[p] == o.dist[k], "trial %d: rider %d distance %d, reference %d", t, p, o.dist[k],
            p >= 0 && p < MAX_P ? ref[p] : -2);
      if (p >= 0 && p < MAX_P)
        seen[p]++;
      if (k > 0)
        CHECK(o.dist[k - 1] < o.dist[k] || (o.dist[k - 1] == o.dist[k] && o.player[k - 1] < o.player[k]),
              "trial %d: selection not sorted by (distance, index) at %d", t, k);
      compared++;
    }
    for (int i = 1; i < MAX_P; i++)
      CHECK(seen[i] == (ref[i] >= 0), "trial %d: rider %d selected %d times, reference reachable %d", t, i, seen[i],
            ref[i] >= 0);

    /* top-k is a prefix of the full ordering */
    OppSelection three;
    opp_select(&m, 3, &three);
    CHECK(three.count == (o.count < 3 ? o.count : 3), "trial %d: k=3 count %d", t, three.count);
    for (int k = 0; k < three.count; k++)
      CHECK(three.player[k] == o.player[k] && three.dist[k] == o.dist[k], "trial %d: k=3 is not a prefix", t);

    for (int i = 1; i < n; i++)
      if (m.alive[i]) {
        unreachable += ref[i] < 0;
        int dr = abs(m.row[i] - m.row[0]), dc = abs(m.col[i] - m.col[0]);
        dr = dr < 128 - dr ? dr : 128 - dr;
        dc = dc < 128 - dc ? dc : 128 - dc;
        longer_than_manhattan += ref[i] > dr + dc;
      }
  }
  printf("random boards: %ld selections checked; %ld riders unreachable, %ld riders with path longer than straight line\n",
         compared, unreachable, longer_than_manhattan);
}

int main(void) {
  scenarios();
  randomized();
  if (failures) {
    printf("FAILED: %d mismatches\n", failures);
    return 1;
  }
  printf("OK: opponent selection matches every scenario and the independent reference.\n");
  return 0;
}
