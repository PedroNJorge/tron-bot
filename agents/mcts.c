#define _POSIX_C_SOURCE 199309L

#include "mcts.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../engine/encoder.h"
#include "../engine/net.h"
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

// Scratch memory of the opponent rule.
typedef struct {
  uint32_t stamp[128 * 128];
  uint8_t reach[128 * 128]; // number of (rider, move) pairs that can enter each cell next turn
  uint32_t generation;
} Scratch;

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
  int opponents;    // OPPONENTS_UNIFORM or OPPONENTS_FITTED
  Scratch *scratch;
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

// Uniform over free moves: the step-1 opponent model.
static void sample_uniform(Mcts *tree, State *state) {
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

/*
 * The fitted opponent rule: a softmax over the free moves of 9 features, fitted
 * on the tournament transcripts (top-1 agreement with the real bots 84.8%).
 *   0 forward   1 left   2 the target has exactly 1 / 3 blocked neighbours,
 *   3 exactly 2 / 4 exactly 3 (the cell we come from is not counted)
 *   5 blocked diagonal cells / 4
 *   6 another rider can enter the target next turn
 *   7 free cells reachable from the target (counted up to 64) / 64
 *   8 fewer than 64 cells are reachable
 */
static const float RULE_W[9] = {1.26790795f, 0.05090288f, 2.47439678f, 6.62334069f, 1.44994582f,
                                -3.65333150f, -6.85286231f, 5.20690717f, -2.81591159f};

static int cell_of(ui y, ui x) { return (int)(y * 128 + x); }

// Counts, for every cell, the (rider, move) pairs that can enter it; remembers the cells touched.
static int reach_mark(const State *state, uint8_t *reach, int cells[3 * MAX_P]) {
  int count = 0;
  for (int player = 0; player < MAX_P; player++) {
    if (!(state->playern & (1u << player)))
      continue;
    ui packed = state->players[player];
    for (int move = 0; move < 3; move++) {
      ui y, x;
      move_xy(packed & 127, (packed >> 8) & 127, (((packed >> 16) & 3) + TURN[move]) & 3, &y, &x);
      cells[count] = cell_of(y, x);
      reach[cells[count++]]++;
    }
  }
  return count;
}

// Free cells connected to `start`, counting `start`, up to 64.
static int flood_capped(const State *state, Scratch *scratch, int start) {
  uint16_t queue[80];
  if (++scratch->generation == 0) {
    memset(scratch->stamp, 0, sizeof scratch->stamp);
    scratch->generation = 1;
  }
  uint32_t mark = scratch->generation;
  const uc *board = &state->board[0][0];
  int head = 0, tail = 0;
  queue[tail++] = (uint16_t)start;
  scratch->stamp[start] = mark;
  while (head < tail && tail < 64) {
    int cell = queue[head++], y = cell >> 7, x = cell & 127;
    int next[4] = {(((y + 1) & 127) << 7) | x, (y << 7) | ((x - 1) & 127),
                   (((y - 1) & 127) << 7) | x, (y << 7) | ((x + 1) & 127)};
    for (int d = 0; d < 4; d++)
      if (!board[next[d]] && scratch->stamp[next[d]] != mark) {
        scratch->stamp[next[d]] = mark;
        queue[tail++] = (uint16_t)next[d];
      }
  }
  return tail < 64 ? tail : 64;
}

/* Probabilities of the rule for `player` (0 for blocked moves). reach must have
 * been filled by reach_mark() from the same board. Returns the number of free moves. */
static int rule_probs(const State *state, int player, const uint8_t *reach, Scratch *scratch, float probs[3]) {
  ui packed = state->players[player];
  ui row = packed & 127, column = (packed >> 8) & 127, heading = (packed >> 16) & 3;
  float logit[3], top = -1e30f;
  int free_count = 0;
  for (int move = 0; move < 3; move++) {
    probs[move] = 0.0f;
    ui y, x;
    move_xy(row, column, (heading + TURN[move]) & 3, &y, &x);
    if (state->board[y][x])
      continue;
    int blocked = -1; // the cell we come from is always occupied
    for (int k = 0; k < 4; k++) {
      ui ny, nx;
      move_xy(y, x, (ui)k, &ny, &nx);
      blocked += state->board[ny][nx] != 0;
    }
    int diagonal = 0;
    for (int u = -1; u <= 1; u += 2)
      for (int v = -1; v <= 1; v += 2)
        diagonal += state->board[(y + (ui)u) & 127][(x + (ui)v) & 127] != 0;
    int cell = cell_of(y, x);
    int space = flood_capped(state, scratch, cell);
    float z = (move == 0 ? RULE_W[0] : 0.0f) + (move == 1 ? RULE_W[1] : 0.0f) +
              (blocked == 1 ? RULE_W[2] : 0.0f) + (blocked == 2 ? RULE_W[3] : 0.0f) +
              (blocked == 3 ? RULE_W[4] : 0.0f) + RULE_W[5] * (float)diagonal / 4.0f +
              (reach[cell] >= 2 ? RULE_W[6] : 0.0f) + // our own move always counts once
              RULE_W[7] * (float)space / 64.0f + (space < 64 ? RULE_W[8] : 0.0f);
    logit[move] = z;
    probs[move] = 1.0f; // marks the move as free
    free_count++;
    if (z > top)
      top = z;
  }
  float sum = 0.0f;
  for (int move = 0; move < 3; move++)
    if (probs[move] > 0.0f) {
      probs[move] = expf(logit[move] - top);
      sum += probs[move];
    }
  for (int move = 0; move < 3 && sum > 0.0f; move++)
    probs[move] /= sum;
  return free_count;
}

static void sample_fitted(Mcts *tree, State *state) {
  Scratch *scratch = tree->scratch;
  int cells[3 * MAX_P];
  // Counted before anyone turns, so the order of the riders does not matter.
  int touched = reach_mark(state, scratch->reach, cells);
  for (int player = 1; player < MAX_P; player++) {
    if (!(state->playern & (1u << player)))
      continue;
    float probs[3];
    if (!rule_probs(state, player, scratch->reach, scratch, probs))
      continue;
    float draw = (float)(next_random(tree) >> 40) / (float)(1 << 24), total = 0.0f;
    int move = 0;
    for (int m = 0; m < 3; m++)
      if (probs[m] > 0.0f) {
        move = m;
        total += probs[m];
        if (draw < total)
          break;
      }
    set_move(state, player, move);
  }
  for (int i = 0; i < touched; i++)
    scratch->reach[cells[i]]--;
}

// Moves for every opponent, from the board before anyone moves.
static void sample_opponents(Mcts *tree, State *state) {
  if (tree->opponents == OPPONENTS_FITTED)
    sample_fitted(tree, state);
  else
    sample_uniform(tree, state);
}

int mcts_rule_probs(const State *state, int player, float probs[3]) {
  static Scratch scratch;
  int cells[3 * MAX_P];
  int touched = reach_mark(state, scratch.reach, cells);
  int free_count = rule_probs(state, player, scratch.reach, &scratch, probs);
  for (int i = 0; i < touched; i++)
    scratch.reach[cells[i]]--;
  return free_count;
}

// Most probable move of the rule for player 0 (0 when trapped).
int choose_rule_move(const State *state) {
  float probs[3];
  if (!mcts_rule_probs(state, 0, probs))
    return 0;
  int best = 0;
  for (int move = 1; move < 3; move++)
    if (probs[move] > probs[best])
      best = move;
  return best;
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
  tree->scratch = calloc(1, sizeof *tree->scratch);
  if (!tree->nodes || !tree->scratch) {
    free(tree->nodes);
    free(tree->scratch);
    free(tree);
    return NULL;
  }
  tree->opponents = OPPONENTS_FITTED;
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
  free(tree->scratch);
  free(tree);
}

void mcts_set_opponents(Mcts *tree, int model) { tree->opponents = model; }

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

/* The same loop as mcts_run, with the network in C as the evaluator: its policy
 * (over the free moves) is the prior and its value is backed up. */
int mcts_run_net(Mcts *tree, Net *net, int time_ms, int max_simulations) {
  if (!net || (time_ms <= 0 && max_simulations <= 0) || !(tree->root.playern & 1u) || tree->pending >= 0)
    return 0;
  double deadline = now_ms() + time_ms;
  int simulations = 0;
  State leaf;
  uint8_t occupied[ENC_BITS];
  int16_t heads[ENC_HEADS];
  float features[ENC_FEATURES], logits[3], value;
  while (max_simulations <= 0 || simulations < max_simulations) {
    if (time_ms > 0 && now_ms() >= deadline)
      break;
    int is_root = !tree->root_ready;
    if (mcts_select(tree, &leaf) == MCTS_NEEDS_EVAL) {
      tron_encode(&leaf, occupied, heads, features);
      net_forward(net, occupied, heads, features, logits, &value);
      int any_free = features[0] > 0.5f || features[4] > 0.5f || features[8] > 0.5f;
      float prior[3], top = -1e30f, sum = 0.0f;
      for (int move = 0; move < 3; move++) {
        int free_move = features[4 * move] > 0.5f;
        prior[move] = (free_move || !any_free) ? logits[move] : -1e30f;
        if (prior[move] > top)
          top = prior[move];
      }
      for (int move = 0; move < 3; move++) {
        prior[move] = expf(prior[move] - top);
        sum += prior[move];
      }
      for (int move = 0; move < 3; move++)
        prior[move] /= sum;
      mcts_backup(tree, prior, value);
    }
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
