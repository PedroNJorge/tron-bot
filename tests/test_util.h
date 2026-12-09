/* Shared helpers for the C test programs: checks, a small deterministic RNG,
   random and structured positions, and a clock. Include after <stdio.h>, <stdlib.h>,
   <string.h>, <time.h> and the header under test. */
#ifndef TEST_UTIL_H
#define TEST_UTIL_H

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

static unsigned long long rng_state = 0xD1B54A32D192ED03ULL;
static unsigned rnd(void) {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return (unsigned)(rng_state >> 11);
}

static void random_state(State *s, int *n_out, int density, int window) {
  memset(s, 0, sizeof *s);
  int n = 2 + rnd() % 15;
  int base_r = rnd() % 128, base_c = rnd() % 128;
  for (int r = 0; r < 128; r++)
    for (int c = 0; c < 128; c++)
      s->board[r][c] = (int)(rnd() % 100) < density;
  for (int i = 0; i < n; i++) {
    for (;;) {
      int r = (base_r + rnd() % window) & 127, c = (base_c + rnd() % window) & 127, clash = 0;
      for (int j = 0; j < i; j++)
        clash |= (int)(s->players[j] & 127) == r && (int)((s->players[j] >> 8) & 127) == c;
      if (clash)
        continue;
      s->players[i] = (unsigned)r | ((unsigned)c << 8) | ((unsigned)(rnd() & 3) << 16);
      s->board[r][c] = 1;
      break;
    }
  }
  s->playern = (1u << n) - 1;
  if (n > 3 && rnd() % 2)
    s->playern &= ~(1u << (1 + rnd() % (n - 1))); /* a dead rider */
  *n_out = n;
}

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}


void state_advance(State *state); /* engine/G.c */

/* A position after `rounds` rounds of 16 riders that mostly go straight (long walls, like real games). */
static void structured_state(State *s, int rounds) {
  memset(s, 0, sizeof *s);
  for (int i = 0; i < 16; i++) {
    int r = (i * 8) % 128, c = (((i * 13) % 16) * 8) % 128;
    s->players[i] = (unsigned)r | ((unsigned)c << 8) | ((unsigned)(rnd() & 3) << 16);
    s->board[r][c] = 1;
  }
  s->playern = (1u << 16) - 1;
  const int dr[4] = {1, 0, -1, 0}, dc[4] = {0, -1, 0, 1}, turn[3] = {0, 3, 1};
  for (int round = 0; round < rounds; round++) {
    for (int i = 0; i < 16; i++) {
      if (!((s->playern >> i) & 1))
        continue;
      unsigned p = s->players[i];
      int r = p & 127, c = (p >> 8) & 127, dir = (p >> 16) & 3, pick = dir;
      int want = (rnd() % 12 == 0) ? 1 + (int)(rnd() % 2) : 0; /* turn about once in 12 steps */
      for (int k = 0; k < 3; k++) {
        int d = (dir + turn[(want + k) % 3]) & 3;
        if (!s->board[(r + dr[d]) & 127][(c + dc[d]) & 127]) {
          pick = d;
          break;
        }
      }
      s->players[i] = (p & 0xffffu) | ((unsigned)pick << 16);
    }
    state_advance(s);
  }
  /* make an alive rider player 0 */
  for (int j = 0; j < 16; j++)
    if ((s->playern >> j) & 1) {
      unsigned tmp = s->players[0];
      s->players[0] = s->players[j];
      s->players[j] = tmp;
      unsigned b0 = s->playern & 1u, bj = (s->playern >> j) & 1u;
      s->playern = (s->playern & ~(1u | (1u << j))) | bj | (b0 << j);
      break;
    }
}


#endif