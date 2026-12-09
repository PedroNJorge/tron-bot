#include "mcts17tree.h"

#include <math.h>
#include <stdlib.h>

// One simulation is one complete game played from the current position.
#define simN 1000
#define UCB_C 1.4142135623730951

// Move order used by every agent in this project: 0 = forward, 1 = left, 2 = right.
static const int turns[3] = {0, -1, 1};

/*
 * Every player owns an independent tree. A node only stores that player's own
 * move history; the other players are part of the simulated game state, not of
 * the tree. This keeps each tree small while still letting a simulation see how
 * everybody's choices interact.
 */
typedef struct node {
  double win;
  ui sim;
  struct node *children[3];
  struct node *parent;
  uc move;
} Node;

void random_move_straight(State *S, ui player) {
  ui t = S->players[player];
  ui y = t & 127, x = t >> 8 & 127, dir = (t >> 16) & 3, ny, nx;
  move_xy(y, x, dir, &ny, &nx);
  if (S->board[ny][nx]) {
    ui r = rand() & 2;
    ui ndir = (dir + 1 - r) & 3;
    move_xy(y, x, ndir, &ny, &nx);
    if (S->board[ny][nx]) {
      ndir = ndir ^ 2;
    }
    S->players[player] ^= (dir ^ ndir) << 16;
  }
}

static Node *new_node(Node *parent, int move) {
  Node *n = calloc(1, sizeof(*n));
  if (!n)
    return NULL;
  n->parent = parent;
  n->move = (uc)move;
  return n;
}

static void free_tree(Node *n) {
  if (!n)
    return;
  for (int i = 0; i < 3; i++)
    free_tree(n->children[i]);
  free(n);
}

// Create all three children of a leaf. On allocation failure the node stays a
// leaf, so the simulation can still fall back to a random rollout.
static int expand(Node *n) {
  for (int i = 0; i < 3; i++) {
    n->children[i] = new_node(n, i);
    if (!n->children[i]) {
      for (int j = 0; j < i; j++) {
        free(n->children[j]);
        n->children[j] = NULL;
      }
      return 0;
    }
  }
  return 1;
}

static int has_children(const Node *n) {
  return n->children[0] != NULL;
}

static Node *select_child(Node *n) {
  Node *best = NULL;
  double best_score = -1.0;
  double log_parent = log((double)n->sim + 1.0);

  for (int i = 0; i < 3; i++) {
    Node *child = n->children[i];
    if (!child)
      continue;

    double score;
    if (child->sim == 0) {
      // An unvisited move is always worth trying before reusing a visited one.
      score = 1e18;
    } else {
      score = child->win / (double)child->sim +
              UCB_C * sqrt(log_parent / (double)child->sim);
    }

    if (score > best_score) {
      best_score = score;
      best = child;
    }
  }
  return best;
}

// Change only this player's heading; state_advance() performs the actual move.
static void apply_move(State *S, ui player, int move) {
  ui packed = S->players[player];
  int direction = (packed >> 16) & 3;
  int next = (direction + turns[move] + 4) & 3;
  S->players[player] = (packed & ~(3u << 16)) | ((ui)next << 16);
}

static void backpropagate(Node *n, double weight) {
  while (n) {
    n->win += weight;
    n->sim++;
    n = n->parent;
  }
}

/*
 * A finish is worth 1, second place 1/2, third 1/3, and so on. Ties share the
 * same rank and therefore the same weight. Keeping the reward in (0, 1] makes
 * it usable directly by the UCB formula above.
 */
static double rank_weight(int rank, int players) {
  if (players <= 0)
    return 0.0;
  if (rank < 1 || rank > players)
    rank = players;
  return 1.0 / (double)rank;
}

int choose_mcts17tree_move(const State *S) {
  if (!S || !(S->playern & 1u))
    return 0;

  Node *trees[MAX_P] = {0};
  int players = __builtin_popcount(S->playern);

  for (int p = 0; p < MAX_P; p++) {
    if (!(S->playern & (1u << p)))
      continue;
    trees[p] = new_node(NULL, 0);
    if (!trees[p]) {
      for (int q = 0; q < MAX_P; q++)
        free_tree(trees[q]);
      return 0;
    }
  }

  for (int simulation = 0; simulation < simN; simulation++) {
    State sim = *S;
    Node *current[MAX_P] = {0};
    Node *path_end[MAX_P] = {0};
    uc following[MAX_P] = {0};
    int rank[MAX_P];

    for (int p = 0; p < MAX_P; p++) {
      rank[p] = -1;
      if (!trees[p])
        continue;
      current[p] = trees[p];
      path_end[p] = trees[p];
      following[p] = 1;
    }

    while (__builtin_popcount(sim.playern) > 1) {
      for (int p = 0; p < MAX_P; p++) {
        if (!(sim.playern & (1u << p)))
          continue;

        if (!following[p]) {
          // This player already reached the end of its tree in this
          // simulation, so the rest of its game is a random rollout.
          random_move_straight(&sim, p);
          continue;
        }

        Node *node = current[p];
        if (has_children(node)) {
          Node *child = select_child(node);
          if (child) {
            current[p] = child;
            path_end[p] = child;
            apply_move(&sim, p, child->move);
          } else {
            // Defensive fallback: a node with children should always have a
            // selectable child.
            following[p] = 0;
            random_move_straight(&sim, p);
          }
        } else {
          // Leaf: expand at most once per player per simulation, then roll out.
          if (expand(node)) {
            int choice = rand() % 3;
            Node *child = node->children[choice];
            current[p] = child;
            path_end[p] = child;
            apply_move(&sim, p, choice);
          } else {
            random_move_straight(&sim, p);
          }
          following[p] = 0;
        }
      }

      ui before = sim.playern;
      state_advance(&sim);

      // Everyone who died on this step is tied for the rank immediately after
      // the players that are still alive.
      ui died = before & ~sim.playern;
      if (died) {
        int remaining = __builtin_popcount(sim.playern);
        for (int p = 0; p < MAX_P; p++)
          if (died & (1u << p))
            rank[p] = remaining + 1;
      }
    }

    int remaining = __builtin_popcount(sim.playern);
    if (remaining == 1) {
      for (int p = 0; p < MAX_P; p++)
        if (sim.playern & (1u << p))
          rank[p] = 1;
    }

    for (int p = 0; p < MAX_P; p++) {
      if (!trees[p])
        continue;
      if (rank[p] < 1)
        rank[p] = remaining + 1;
      backpropagate(path_end[p], rank_weight(rank[p], players));
    }
  }

  // Pick the most visited root move. Prefer a move that is legal on the real
  // board when one exists; an illegal move only leads to an immediate crash.
  int best_move = 0;
  ui best_sim = 0;
  double best_win = -1.0;
  Node *root = trees[0];

  if (root && has_children(root)) {
    ui packed = S->players[0];
    ui row = packed & 127, column = (packed >> 8) & 127;
    int heading = (packed >> 16) & 3;
    int have_legal = 0;

    for (int move = 0; move < 3; move++) {
      if (!root->children[move])
        continue;
      int direction = (heading + turns[move] + 4) & 3;
      ui ny, nx;
      move_xy(row, column, direction, &ny, &nx);
      if (!S->board[ny][nx]) {
        have_legal = 1;
        break;
      }
    }

    for (int move = 0; move < 3; move++) {
      Node *child = root->children[move];
      if (!child)
        continue;

      if (have_legal) {
        int direction = (heading + turns[move] + 4) & 3;
        ui ny, nx;
        move_xy(row, column, direction, &ny, &nx);
        if (S->board[ny][nx])
          continue;
      }

      double average = child->sim ? child->win / (double)child->sim : -1.0;
      if (child->sim > best_sim ||
          (child->sim == best_sim && average > best_win)) {
        best_sim = child->sim;
        best_win = average;
        best_move = move;
      }
    }
  }

  for (int p = 0; p < MAX_P; p++)
    free_tree(trees[p]);

  return best_move;
}
