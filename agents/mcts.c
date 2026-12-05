#define _POSIX_C_SOURCE 199309L

#include "mcts.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../engine/utils.h"

#define MAX_DEPTH 512
#define DEFAULT_NODES 200000
#define DEFAULT_C_PUCT 2.0f
#define DEFAULT_RIDERS 16

typedef struct {
  float w[3];    // sum of results per move
  float p[3];    // prior per move (running average of evaluations)
  int n[3];      // times chosen
  int m[3];      // times here while the move was available
  int child[3];  // node index, -1 = not created
  float value;   // first evaluation, used for unvisited moves
  int evals;     // evaluations averaged into p
} Node;

typedef struct {
  int node, move, available;
} Step;

struct mcts {
  Node *nodes;
  int max_nodes, node_count;
  float c_puct;
  uint64_t rng;
  int riders, max_depth;
  State root;
  Step path[MAX_DEPTH];
  int depth;
  int pending;      // -1 = nothing waiting, otherwise node to receive prior
  int store_value;  // the pending node is new: remember its value
  int root_ready;   // the root has been evaluated
};

static const int TURN[3] = {0, 3, 1}; // added to the heading, modulo 4

static uint64_t next_random(Mcts *tree) {
  uint64_t x = tree->rng;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  tree->rng = x;
  return x * 2685821657736338717ULL;
}

// Bit k set when relative move k leads to a free cell.
static int free_moves(const State *state, int player) {
  ui packed = state->players[player];
  ui row = packed & 127, column = (packed >> 8) & 127, heading = (packed >> 16) & 3;
  int mask = 0;
  for (int move = 0; move < 3; move++) {
    ui y, x;
    move_xy(row, column, (heading + TURN[move]) & 3, &y, &x);
    if (!state->board[y][x])
      mask |= 1 << move;
  }
  return mask;
}

static void set_move(State *state, int player, int move) {
  ui packed = state->players[player];
  ui heading = (((packed >> 16) & 3) + TURN[move]) & 3;
  state->players[player] = (packed & 0xFFFF) | (heading << 16);
}

/* Step-1 opponent model: uniform over free moves, forward when trapped.
 * Reads the board before anyone moves, so it never depends on our choice. */
static void sample_opponents(Mcts *tree, State *state) {
  for (int player = 1; player < MAX_P; player++) {
    if (!(state->playern & (1u << player)))
      continue;
    int mask = free_moves(state, player);
    if (!mask)
      continue;
    int skip = (int)((next_random(tree) >> 32) % (unsigned)__builtin_popcount(mask));
    while (skip--)
      mask &= mask - 1;
    set_move(state, player, __builtin_ctz(mask));
  }
}

float mcts_death_value(int survivors, int dying_with, int riders) {
  float rank = 1.0f + (float)survivors + 0.5f * (float)dying_with;
  float value = 1.0f - 2.0f * (rank - 1.0f) / (float)(riders - 1);
  return value < -1.0f ? -1.0f : value > 1.0f ? 1.0f : value;
}

static void init_node(Node *node) {
  memset(node, 0, sizeof *node);
  for (int move = 0; move < 3; move++) {
    node->p[move] = 1.0f / 3.0f;
    node->child[move] = -1;
  }
}

Mcts *mcts_create(int max_nodes, float c_puct, uint64_t seed, int riders) {
  if (max_nodes < 1 || riders < 2)
    return NULL;
  Mcts *tree = calloc(1, sizeof *tree);
  if (!tree)
    return NULL;
  tree->nodes = malloc((size_t)max_nodes * sizeof *tree->nodes);
  if (!tree->nodes) {
    free(tree);
    return NULL;
  }
  tree->max_nodes = max_nodes;
  tree->c_puct = c_puct;
  tree->rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
  tree->riders = riders;
  tree->pending = -1;
  return tree;
}

void mcts_destroy(Mcts *tree) {
  if (!tree)
    return;
  free(tree->nodes);
  free(tree);
}

void mcts_reset(Mcts *tree, const State *root) {
  tree->root = *root;
  tree->node_count = 1;
  tree->depth = 0;
  tree->max_depth = 0;
  tree->pending = -1;
  tree->root_ready = 0;
  init_node(&tree->nodes[0]);
}

static int select_move(const Mcts *tree, const Node *node, int available) {
  float prior_sum = 0.0f, value_sum = node->value;
  int visits = 1;
  for (int move = 0; move < 3; move++) {
    value_sum += node->w[move];
    visits += node->n[move];
    if (available & (1 << move))
      prior_sum += node->p[move];
  }
  float unvisited = value_sum / (float)visits;

  int best = -1;
  float best_score = 0.0f;
  for (int move = 0; move < 3; move++) {
    if (!(available & (1 << move)))
      continue;
    float prior = prior_sum > 0.0f ? node->p[move] / prior_sum
                                   : 1.0f / (float)__builtin_popcount(available);
    float q = node->n[move] ? node->w[move] / (float)node->n[move] : unvisited;
    int seen = node->m[move] > 0 ? node->m[move] : 1;
    float score = q + tree->c_puct * prior * sqrtf((float)seen) / (1.0f + (float)node->n[move]);
    if (best < 0 || score > best_score) {
      best = move;
      best_score = score;
    }
  }
  return best;
}

static void backup_path(Mcts *tree, float value) {
  for (int i = 0; i < tree->depth; i++) {
    const Step *step = &tree->path[i];
    Node *node = &tree->nodes[step->node];
    node->n[step->move]++;
    node->w[step->move] += value;
    for (int move = 0; move < 3; move++)
      if (step->available & (1 << move))
        node->m[move]++;
  }
  if (tree->depth > tree->max_depth)
    tree->max_depth = tree->depth;
}

/* Our move plus a sample of everyone else's, applied at once. If that ends the
 * game for us, stores the result in *value and returns 1. */
static int play_turn(Mcts *tree, State *state, int move, float *value) {
  set_move(state, 0, move);
  sample_opponents(tree, state);
  unsigned before = state->playern;
  state_advance(state); // everyone moves at once

  if (!(state->playern & 1u)) {
    int survivors = __builtin_popcount(state->playern);
    int dying_with = __builtin_popcount(before & ~state->playern) - 1;
    int alive = __builtin_popcount(before);
    int riders = alive > tree->riders ? alive : tree->riders;
    *value = mcts_death_value(survivors, dying_with, riders);
    return 1;
  }
  if (state->playern == 1u && (tree->root.playern & ~1u)) {
    *value = 1.0f; // last rider standing
    return 1;
  }
  return 0;
}

int mcts_select(Mcts *tree, State *leaf) {
  if (tree->pending >= 0)
    return -1;
  tree->depth = 0;

  if (!(tree->root.playern & 1u))
    return MCTS_TERMINAL;
  if (!tree->root_ready) {
    *leaf = tree->root;
    tree->pending = 0;
    tree->store_value = 1;
    return MCTS_NEEDS_EVAL;
  }

  *leaf = tree->root; // fresh board every simulation
  int node = 0;
  float value;
  for (;;) {
    int available = free_moves(leaf, 0);
    if (!available && tree->depth > 0) {
      /* Trapped in this sample: we die whatever we do. The result belongs to
       * the moves that led here, not to any move at this node. */
      play_turn(tree, leaf, 0, &value);
      backup_path(tree, value);
      return MCTS_TERMINAL;
    }
    int move = available ? select_move(tree, &tree->nodes[node], available) : 0;
    tree->path[tree->depth++] = (Step){node, move, available};
    if (play_turn(tree, leaf, move, &value)) {
      backup_path(tree, value);
      return MCTS_TERMINAL;
    }

    int child = tree->nodes[node].child[move];
    if (child >= 0 && tree->depth < MAX_DEPTH) {
      node = child;
      continue;
    }

    // A move without a child is a new leaf, however old its parent node is.
    if (child < 0 && tree->node_count < tree->max_nodes) {
      child = tree->node_count++;
      init_node(&tree->nodes[child]);
      tree->nodes[node].child[move] = child;
      tree->pending = child;
      tree->store_value = 1;
    } else { // depth limit or pool full: evaluate without expanding
      tree->pending = child >= 0 ? child : node;
      tree->store_value = 0;
    }
    return MCTS_NEEDS_EVAL;
  }
}

void mcts_backup(Mcts *tree, const float prior[3], float value) {
  if (tree->pending < 0)
    return;
  Node *node = &tree->nodes[tree->pending];

  if (prior) {
    float sum = prior[0] + prior[1] + prior[2];
    if (sum > 0.0f) {
      node->evals++;
      for (int move = 0; move < 3; move++)
        node->p[move] = node->evals == 1
                            ? prior[move] / sum
                            : node->p[move] + (prior[move] / sum - node->p[move]) / (float)node->evals;
    }
  }
  if (tree->store_value)
    node->value = value;

  if (!tree->root_ready)
    tree->root_ready = 1; // root evaluation is not a simulation
  else
    backup_path(tree, value);
  tree->pending = -1;
}

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return 1000.0 * (double)t.tv_sec + (double)t.tv_nsec / 1e6;
}

// Placeholder for the network's value head: uniform in [-1, 1].
static float random_value(Mcts *tree) {
  return (float)(next_random(tree) >> 40) / (float)(1 << 23) - 1.0f;
}

int mcts_run(Mcts *tree, int time_ms, int max_simulations) {
  if ((time_ms <= 0 && max_simulations <= 0) || !(tree->root.playern & 1u) || tree->pending >= 0)
    return 0;
  double deadline = now_ms() + time_ms;
  int simulations = 0;
  State leaf;
  while (max_simulations <= 0 || simulations < max_simulations) {
    if (time_ms > 0 && now_ms() >= deadline)
      break;
    int is_root = !tree->root_ready;
    if (mcts_select(tree, &leaf) == MCTS_NEEDS_EVAL)
      mcts_backup(tree, NULL, random_value(tree));
    simulations += !is_root;
  }
  return simulations;
}

// A free move that no opponent can also enter, otherwise any free move.
static int safe_move(const State *state) {
  int mask = free_moves(state, 0);
  ui packed = state->players[0];
  for (int move = 0; move < 3; move++) {
    ui y, x;
    move_xy(packed & 127, (packed >> 8) & 127, (((packed >> 16) & 3) + TURN[move]) & 3, &y, &x);
    if ((mask & (1 << move)) && !opponent_can_reach(state, (int)y, (int)x))
      return move;
  }
  return mask ? __builtin_ctz(mask) : 0;
}

int mcts_best_move(const Mcts *tree) {
  if (!(tree->root.playern & 1u))
    return 0;
  const Node *root = &tree->nodes[0];
  int available = free_moves(&tree->root, 0);
  int best = -1;
  for (int move = 0; move < 3; move++) {
    if (!(available & (1 << move)) || !root->n[move])
      continue;
    if (best < 0 || root->n[move] > root->n[best] ||
        (root->n[move] == root->n[best] && root->w[move] > root->w[best]))
      best = move;
  }
  return best >= 0 ? best : safe_move(&tree->root);
}

void mcts_root_stats(const Mcts *tree, int visits[3], int available[3], float q[3]) {
  const Node *root = &tree->nodes[0];
  for (int move = 0; move < 3; move++) {
    visits[move] = root->n[move];
    available[move] = root->m[move];
    q[move] = root->n[move] ? root->w[move] / (float)root->n[move] : 0.0f;
  }
}

// Below the root, a move can only be chosen while it is available, so n <= m.
int mcts_inconsistent_stats(const Mcts *tree) {
  int count = 0;
  for (int i = 1; i < tree->node_count; i++)
    for (int move = 0; move < 3; move++)
      count += tree->nodes[i].n[move] > tree->nodes[i].m[move];
  return count;
}

int mcts_node_count(const Mcts *tree) { return tree->node_count; }
int mcts_max_depth(const Mcts *tree) { return tree->max_depth; }

int choose_mcts_move(const State *state, int time_ms) {
  static Mcts *tree;
  if (!state || !(state->playern & 1u))
    return 0;
  int available = free_moves(state, 0);
  if (!(available & (available - 1))) // zero or one free move: nothing to search
    return available ? __builtin_ctz(available) : 0;
  if (!tree)
    tree = mcts_create(DEFAULT_NODES, DEFAULT_C_PUCT, (uint64_t)(now_ms() * 1000.0), DEFAULT_RIDERS);
  if (!tree)
    return safe_move(state);
  mcts_reset(tree, state);
  mcts_run(tree, time_ms > 0 ? time_ms : 1, 0);
  return mcts_best_move(tree);
}
