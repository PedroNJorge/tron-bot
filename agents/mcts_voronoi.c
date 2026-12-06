#include "mcts_voronoi.h"

#include <math.h>
#include <stdlib.h>

#include "../engine/evaluation.h"

// Simulations per move choice. Keep modest; each step does Voronoi scoring.
#define simN 20000
#define UCB_C 1.4142135623730951
#define ROLLOUT_DEPTH 0

// 0 = forward, 1 = left, 2 = right.
static const int turns[3] = {0, -1, 1};

typedef struct node {
  double win;
  ui sim;
  struct node *children[3];
  struct node *parent;
  uc move;
} Node;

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

static int has_children(const Node *n) { return n->children[0] != NULL; }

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

static void backpropagate(Node *n, double weight) {
  while (n) {
    n->win += weight;
    n->sim++;
    n = n->parent;
  }
}

// Collect alive player positions. Player 0 is always index 0 in out_positions.
static int collect_positions(const State *S, int positions[MAX_P][2]) {
  int count = 0;
  if (S->playern & 1u) {
    ui p0 = S->players[0];
    positions[count][0] = p0 & 127;
    positions[count][1] = (p0 >> 8) & 127;
    count++;
  }
  for (int p = 1; p < MAX_P; p++) {
    if (!(S->playern & (1u << p)))
      continue;
    ui packed = S->players[p];
    positions[count][0] = packed & 127;
    positions[count][1] = (packed >> 8) & 127;
    count++;
  }
  return count;
}

// Evaluate current position for player 0 using Voronoi/BFS expansion from all
// alive heads. Opponents are not moved; their heads are static obstacles/sources.
static double voronoi_score(const State *S) {
  int positions[MAX_P][2];
  int count = collect_positions(S, positions);
  if (count <= 0)
    return 0.0;
  if (!(S->playern & 1u))
    return 0.0;
  if (count == 1)
    return 1.0;

  int owner[BOARD_SIZE][BOARD_SIZE];
  if (voronoi(S->board, positions, count, owner) != 0)
    return 0.0;

  int mine = 0;
  int total = 0;
  for (int y = 0; y < BOARD_SIZE; y++) {
    for (int x = 0; x < BOARD_SIZE; x++) {
      int o = owner[y][x];
      if (o < 0)
        continue;
      total++;
      if (o == 0)
        mine++;
    }
  }
  if (total <= 0)
    return 0.0;
  return (double)mine / (double)total;
}

static int move_player0(State *S, int move) {
  ui packed = S->players[0];
  int row = packed & 127;
  int col = (packed >> 8) & 127;
  int dir = (packed >> 16) & 3;
  int ndir = (dir + turns[move] + 4) & 3;
  ui ny, nx;
  move_xy(row, col, ndir, &ny, &nx);
  if (S->board[ny][nx]) {
    S->playern &= ~1u;
    return 0;
  }
  S->board[ny][nx] = 1;
  S->players[0] = ny | (nx << 8) | ((ui)ndir << 16);
  return 1;
}

static int legal_moves_player0(const State *S, int out[3]) {
  int n = 0;
  ui packed = S->players[0];
  int row = packed & 127;
  int col = (packed >> 8) & 127;
  int dir = (packed >> 16) & 3;
  for (int move = 0; move < 3; move++) {
    int ndir = (dir + turns[move] + 4) & 3;
    ui ny, nx;
    move_xy(row, col, ndir, &ny, &nx);
    if (!S->board[ny][nx])
      out[n++] = move;
  }
  return n;
}

static double rollout(State *S) {
  for (int depth = 0; depth < ROLLOUT_DEPTH; depth++) {
    if (!(S->playern & 1u))
      return 0.0;
    int legal[3];
    int nlegal = legal_moves_player0(S, legal);
    if (nlegal == 0) {
      S->playern &= ~1u;
      return 0.0;
    }
    int move = legal[rand() % nlegal];
    if (!move_player0(S, move))
      return 0.0;
  }
  return voronoi_score(S);
}

int choose_mcts_voronoi_move(const State *S) {
  if (!S || !(S->playern & 1u))
    return 0;

  Node *root = new_node(NULL, 0);
  if (!root)
    return 0;

  // Keep opponent positions fixed conceptually; we only read them via state copy.
  for (int simulation = 0; simulation < simN; simulation++) {
    State sim = *S;
    Node *node = root;

    // Selection: follow existing tree while fully expanded.
    while (has_children(node)) {
      Node *child = select_child(node);
      if (!child)
        break;
      if (!move_player0(&sim, child->move)) {
        backpropagate(child, 0.0);
        node = NULL;
        break;
      }
      node = child;
      if (!(sim.playern & 1u))
        break;
    }
    if (!node)
      continue;

    // Expansion at leaf (once).
    if (!(sim.playern & 1u)) {
      backpropagate(node, 0.0);
      continue;
    }
    if (expand(node)) {
      int choice = rand() % 3;
      Node *child = node->children[choice];
      if (!child) {
        backpropagate(node, voronoi_score(&sim));
        continue;
      }
      node = child;
      if (!move_player0(&sim, node->move)) {
        backpropagate(node, 0.0);
        continue;
      }
    }

    // Rollout / evaluation. Opponents are not moved; score uses Voronoi BFS
    // expansion from our simulated head and opponents' static heads.
    double score = rollout(&sim);
    backpropagate(node, score);
  }

  int best_move = 0;
  ui best_sim = 0;
  double best_win = -1.0;
  if (has_children(root)) {
    int legal[3];
    int nlegal = legal_moves_player0(S, legal);
    int have_legal = nlegal > 0;
    for (int move = 0; move < 3; move++) {
      Node *child = root->children[move];
      if (!child)
        continue;
      if (have_legal) {
        int is_legal = 0;
        for (int i = 0; i < nlegal; i++) {
          if (legal[i] == move) {
            is_legal = 1;
            break;
          }
        }
        if (!is_legal)
          continue;
      }
      double avg = child->sim ? child->win / (double)child->sim : -1.0;
      if (child->sim > best_sim || (child->sim == best_sim && avg > best_win)) {
        best_sim = child->sim;
        best_win = avg;
        best_move = move;
      }
    }
  }

  free_tree(root);
  return best_move;
}
