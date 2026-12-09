/*
 * Randomised test of agents/search_model.h against the real engine.
 *
 * For thousands of random positions (sparse and dense boards, riders spread out
 * or packed together so same-cell clashes and head-on swaps happen), play random
 * rounds and check after every round that the model equals engine state_advance():
 *   - same riders alive, same head position and heading for the living ones,
 *   - same occupied cells;
 *   - the result does not depend on the order the riders are moved in;
 *   - unmake of the whole round (and finally of the whole game) restores the model bit for bit, and re-making
 *     the round in another order gives the engine's result again.
 * Build and run with:  make test
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../agents/minimax/search_model.h"

static unsigned long long rng_state = 88172645463325252ULL;
static unsigned rnd(void) {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return (unsigned)(rng_state >> 11);
}

static int failures = 0;
#define CHECK(cond, ...)                                                      \
  do {                                                                        \
    if (!(cond)) {                                                            \
      if (failures < 10) {                                                    \
        printf("FAIL %s:%d: ", __FILE__, __LINE__);                           \
        printf(__VA_ARGS__);                                                  \
        printf("\n");                                                         \
      }                                                                       \
      failures++;                                                             \
    }                                                                         \
  } while (0)

static void compare_with_engine(const Model *m, const State *e, const char *what) {
  for (int i = 0; i < MAX_P; i++) {
    int engine_alive = (e->playern >> i) & 1;
    CHECK(m->alive[i] == engine_alive, "%s: rider %d alive model=%d engine=%d", what, i,
          m->alive[i], engine_alive);
    if (engine_alive && m->alive[i]) {
      unsigned packed = e->players[i];
      CHECK(m->row[i] == (int)(packed & 127) && m->col[i] == (int)((packed >> 8) & 127),
            "%s: rider %d head differs", what, i);
      CHECK(m->dir[i] == (int)((packed >> 16) & 3), "%s: rider %d heading differs", what, i);
    }
  }
  for (int r = 0; r < 128; r++)
    for (int c = 0; c < 128; c++)
      if ((m->board[r][c] != 0) != (e->board[r][c] != 0)) {
        CHECK(0, "%s: cell (%d,%d) model=%d engine=%d", what, r, c, m->board[r][c], e->board[r][c]);
        return;
      }
}

static int same_model(const Model *a, const Model *b) {
  return memcmp(a->board, b->board, sizeof a->board) == 0 &&
         memcmp(a->alive, b->alive, sizeof a->alive) == 0 &&
         memcmp(a->row, b->row, sizeof a->row) == 0 &&
         memcmp(a->col, b->col, sizeof a->col) == 0 &&
         memcmp(a->dir, b->dir, sizeof a->dir) == 0 && a->n == b->n &&
         a->undo_n == b->undo_n && a->round_start == b->round_start;
}

static void shuffle(int *a, int n) {
  for (int i = n - 1; i > 0; i--) {
    int j = rnd() % (i + 1), t = a[i];
    a[i] = a[j];
    a[j] = t;
  }
}

/* Make one round on the model in the given order; moves[] are relative moves. */
static void make_round(Model *m, const int *order, int count, const int *moves) {
  for (int k = 0; k < count; k++)
    model_make(m, order[k], moves[order[k]], k == 0);
}

int main(void) {
  static Model model, snapshot, work, initial_model;
  long stepwise = 0, rounds = 0, deaths = 0, clashes = 0, head_on = 0, deaths_into_trail = 0;
  const int TRIALS = 30000;

  for (int t = 0; t < TRIALS; t++) {
    State e;
    memset(&e, 0, sizeof e);

    int n = 2 + rnd() % 15;                   /* 2..16 riders */
    int packed_start = t % 2;                 /* half the games start crowded */
    int window = packed_start ? 6 + rnd() % 6 : 128;
    int base_r = rnd() % 128, base_c = rnd() % 128;

    int density = rnd() % 40;                 /* 0..39 % random trail cells */
    for (int r = 0; r < 128; r++)
      for (int c = 0; c < 128; c++)
        e.board[r][c] = (int)(rnd() % 100) < density;

    for (int i = 0; i < n; i++) {
      for (;;) {
        int r = (base_r + rnd() % window) & 127, c = (base_c + rnd() % window) & 127;
        int clash = 0;
        for (int j = 0; j < i; j++)
          clash |= ((e.players[j] & 127) == (unsigned)r) && (((e.players[j] >> 8) & 127) == (unsigned)c);
        if (clash)
          continue;
        e.players[i] = (unsigned)r | ((unsigned)c << 8) | ((unsigned)(rnd() & 3) << 16);
        e.board[r][c] = 1;
        break;
      }
    }
    e.playern = (1u << n) - 1;
    if (t % 4 == 3 && n > 2)                  /* some games start with a dead rider */
      e.playern &= ~(1u << (1 + rnd() % (n - 1)));

    model_init(&model, &e);
    memcpy(&initial_model, &model, sizeof model);

    for (int round = 0; round < 60; round++) {
      int living[MAX_P], count = 0;
      for (int i = 0; i < MAX_P; i++)
        if ((e.playern >> i) & 1)
          living[count++] = i;
      if (count == 0)
        break;

      int moves[MAX_P];
      for (int k = 0; k < count; k++) {
        int i = living[k];
        /* Mostly pick a free move so games last; sometimes pick blindly. */
        int choice = rnd() % 3;
        if (rnd() % 4) {
          for (int tries = 0; tries < 3 && !model_move_is_free(&model, i, choice); tries++)
            choice = (choice + 1) % 3;
        }
        moves[i] = choice;
      }

      /* Count the situations the test is meant to cover. */
      for (int a = 0; a < count; a++) {
        int i = living[a];
        int d = (model.dir[i] + MODEL_TURN[moves[i]] + 4) & 3;
        int cell = ((model.row[i] + MODEL_DROW[d]) & 127) * 128 + ((model.col[i] + MODEL_DCOL[d]) & 127);
        for (int b = a + 1; b < count; b++) {
          int j = living[b];
          int dj = (model.dir[j] + MODEL_TURN[moves[j]] + 4) & 3;
          int cj = ((model.row[j] + MODEL_DROW[dj]) & 127) * 128 + ((model.col[j] + MODEL_DCOL[dj]) & 127);
          if (cell == cj && model_move_is_free(&model, i, moves[i]))
            clashes++;
          if (cell == model.row[j] * 128 + model.col[j] && cj == model.row[i] * 128 + model.col[i])
            head_on++;
        }
      }

      memcpy(&snapshot, &model, sizeof model);

      /* Engine: set headings, advance all riders at once. */
      for (int k = 0; k < count; k++) {
        int i = living[k];
        unsigned dir = (((e.players[i] >> 16) & 3) + MODEL_TURN[moves[i]] + 4) & 3;
        e.players[i] = (e.players[i] & 0xffffu) | (dir << 16);
      }
      state_advance(&e);

      /* Model, in a random order. */
      int order[MAX_P];
      for (int k = 0; k < count; k++)
        order[k] = living[k];
      shuffle(order, count);
      make_round(&model, order, count, moves);
      compare_with_engine(&model, &e, "round");

      int died_now = 0;
      for (int k = 0; k < count; k++)
        died_now += !model.alive[living[k]];
      deaths += died_now;
      for (int k = 0; k < count; k++) {
        int i = living[k];
        int d = (snapshot.dir[i] + MODEL_TURN[moves[i]] + 4) & 3;
        if (!model.alive[i] && snapshot.board[(snapshot.row[i] + MODEL_DROW[d]) & 127][(snapshot.col[i] + MODEL_DCOL[d]) & 127])
          deaths_into_trail++;
      }

      /* Order independence + unmake: undo the round, check, redo in another order. */
      memcpy(&work, &model, sizeof model);
      for (int k = 0; k < count; k++)
        model_unmake(&model);
      CHECK(same_model(&model, &snapshot), "unmake did not restore the model (trial %d round %d)", t, round);
      shuffle(order, count);
      make_round(&model, order, count, moves);
      CHECK(same_model(&model, &work), "second order gave a different model (trial %d round %d)", t, round);
      compare_with_engine(&model, &e, "remake");

      /* Partial unmake, as the search does when it tries a sibling move mid-round:
         undo one move at a time and compare with the model after each earlier move. */
      if (rnd() % 8 == 0) {
        static Model steps[MAX_P + 1];
        for (int k = 0; k < count; k++)
          model_unmake(&model);
        memcpy(&steps[0], &model, sizeof model);
        for (int k = 0; k < count; k++) {
          model_make(&model, order[k], moves[order[k]], k == 0);
          memcpy(&steps[k + 1], &model, sizeof model);
        }
        for (int k = count; k >= 1; k--) {
          model_unmake(&model);
          CHECK(same_model(&model, &steps[k - 1]), "partial unmake %d/%d wrong (trial %d round %d)", k, count, t, round);
        }
        make_round(&model, order, count, moves);
        CHECK(same_model(&model, &work), "re-make after partial unmake differs (trial %d round %d)", t, round);
        stepwise++;
      }

      rounds++;
    }

    /* Deep unmake: undo every move of the game; model must equal the initial one. */
    while (model.undo_n > 0)
      model_unmake(&model);
    CHECK(same_model(&model, &initial_model), "deep unmake did not restore the initial model (trial %d)", t);
  }

  printf("stepwise-unmake rounds %ld\n", stepwise);
  printf("trials %d, rounds %ld, rider deaths %ld (into trail %ld, same-cell clashes %ld, head-on swaps %ld)\n",
         TRIALS, rounds, deaths, deaths_into_trail, clashes, head_on);
  if (failures) {
    printf("FAILED: %d mismatches\n", failures);
    return 1;
  }
  printf("OK: model matches state_advance in every round, in any move order, and unmake restores it.\n");
  return 0;
}