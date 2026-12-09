#include "mcts_voronoi.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../engine/evaluation.h"

// Run simulations until this much wall-clock time has elapsed.
#define TIME_LIMIT_MS 1300
#define UCB_C 1.4142135623730951
#define ROLLOUT_DEPTH 0
#define INF_TIME 0x3fffffff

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

// Collect alive player positions. Player 0 is always index 0.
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

static int has_opponents(const State *S) {
  for (int p = 1; p < MAX_P; p++)
    if (S->playern & (1u << p))
      return 1;
  return 0;
}

/*
 * Multi-origin Voronoi with a per-opponent k-move offset.
 *
 * Opponents do not move during the search, so after a branch has advanced our
 * player k times we credit each opponent k moves of expansion too: seeding
 * their BFS from every cell reachable within k moves is equivalent to using
 * their normal BFS distance d with arrival time max(0, d - k). We recompute the
 * distance fields on the current (leaf) board, so our new trail is respected.
 *
 * owner[][] uses the engine convention: -1 blocked/unreachable, -2 tied,
 * 0..count-1 the player that reaches the cell first. Player 0 is us.
 */
static void offset_owner(const State *S, const int positions[][2], int count, int k,
                         int owner[BOARD_SIZE][BOARD_SIZE], int *out_mine, int *out_total) {
  static int best_time[BOARD_SIZE][BOARD_SIZE];
  static int dist[BOARD_SIZE][BOARD_SIZE];

  // INF_TIME is 0x3f3f3f3f so a byte memset fills it; -1 likewise.
  memset(best_time, 0x3f, sizeof(best_time));
  memset(owner, 0xff, sizeof(int) * BOARD_SIZE * BOARD_SIZE);

  for (int p = 0; p < count; p++) {
    if (bfs_distances(S->board, positions[p][0], positions[p][1], dist) < 0)
      continue;

    for (int y = 0; y < BOARD_SIZE; y++) {
      for (int x = 0; x < BOARD_SIZE; x++) {
        if (S->board[y][x])
          continue; // occupied cells are never owned
        int d = dist[y][x];
        if (d < 0)
          continue; // unreachable by this player

        // Player 0 uses its real distance; opponents get k moves of a head
        // start because the branch already advanced us k plies.
        int time = (p == 0) ? d : (d > k ? d - k : 0);

        if (time < best_time[y][x]) {
          best_time[y][x] = time;
          owner[y][x] = p;
        } else if (time == best_time[y][x]) {
          owner[y][x] = -2; // tie: nobody owns it
        }
      }
    }
  }

  int mine = 0, total = 0;
  for (int y = 0; y < BOARD_SIZE; y++) {
    for (int x = 0; x < BOARD_SIZE; x++) {
      if (S->board[y][x])
        continue;
      int o = owner[y][x];
      if (o < 0)
        continue;
      total++;
      if (o == 0)
        mine++;
    }
  }
  *out_mine = mine;
  *out_total = total;
}

// Cheap score used during tree growth. `k` is the number of our moves applied
// in this branch; opponents are credited k moves of BFS expansion.
static double evaluate_leaf(const State *S, int k) {
  if (!(S->playern & 1u))
    return 0.0;

  int positions[MAX_P][2];
  int count = collect_positions(S, positions);
  if (count <= 1) {
    int fill = evaluate_isolated_chamber_fill(S->board, positions[0][0], positions[0][1]);
    if (fill < 0)
      return 0.0;
    return 1.0 - 1.0 / (1.0 + (double)fill / 128.0);
  }

  int owner[BOARD_SIZE][BOARD_SIZE];
  int mine = 0, total = 0;
  offset_owner(S, positions, count, k, owner, &mine, &total);
  return total > 0 ? (double)mine / (double)total : 0.0;
}

// Articulated territory computed from an already-known Voronoi `owner` grid, so
// we do not run a second (expensive) Voronoi pass like
// evaluate_articulated_territory() would. Mirrors engine/evaluation.c.
static int articulated_from_owner(const unsigned char board[BOARD_SIZE][BOARD_SIZE],
                                  const int owner[BOARD_SIZE][BOARD_SIZE],
                                  int row, int column) {
  if (!board[row][column])
    return -1;

  unsigned char region[BOARD_SIZE][BOARD_SIZE];
  int territory = 0;
  for (int y = 0; y < BOARD_SIZE; y++) {
    for (int x = 0; x < BOARD_SIZE; x++) {
      region[y][x] = owner[y][x] != 0;
      territory += owner[y][x] == 0;
    }
  }
  region[row][column] = 1;

  unsigned char articulation[BOARD_SIZE][BOARD_SIZE];
  if (find_articulation_points(region, row, column, articulation) < 0)
    return -1;
  if (!articulation[row][column])
    return territory;

  int largest_branch = 0;
  for (int direction = 0; direction < 4; direction++) {
    ui nr, nc;
    move_xy(row, column, direction, &nr, &nc);
    if (region[nr][nc])
      continue;
    int size = evaluate_reachable_space(region, nr, nc);
    if (size < 0)
      return -1;
    if (size > largest_branch)
      largest_branch = size;
  }
  return largest_branch;
}

// Stronger score used only when choosing among root moves (a few calls per
// turn): reuses the offset Voronoi owner for both the share and articulation.
static double evaluate_root_move(const State *S, int k) {
  if (!(S->playern & 1u))
    return 0.0;

  int positions[MAX_P][2];
  int count = collect_positions(S, positions);
  if (count <= 1) {
    int fill = evaluate_isolated_chamber_fill(S->board, positions[0][0], positions[0][1]);
    if (fill < 0)
      return 0.0;
    return 1.0 - 1.0 / (1.0 + (double)fill / 128.0);
  }

  int owner[BOARD_SIZE][BOARD_SIZE];
  int mine = 0, total = 0;
  offset_owner(S, positions, count, k, owner, &mine, &total);
  if (total <= 0)
    return 0.0;

  int articulated = articulated_from_owner(S->board, owner, positions[0][0], positions[0][1]);
  if (articulated < 0)
    articulated = mine;

  double art_score = (double)articulated / (double)(total + 1);
  double vor_score = (double)mine / (double)total;
  return 0.8 * art_score + 0.2 * vor_score;
}

// Apply a move for player 0 only. Opponents remain static. Returns 0 if the
// move is fatal (blocked or immediately reachable by an opponent).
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

  // Check danger while the destination is still free; opponent_can_reach()
  // treats occupied cells as unreachable.
  int dangerous = has_opponents(S) && opponent_can_reach(S, (int)ny, (int)nx);

  S->board[ny][nx] = 1;
  S->players[0] = ny | (nx << 8) | ((ui)ndir << 16);
  if (dangerous) {
    S->playern &= ~1u;
    return 0;
  }
  return 1;
}

// Legal moves for player 0. `out` gets all legal moves; `safe_out` only those
// an opponent cannot step into next turn.
static int legal_moves_player0(const State *S, int out[3], int safe_out[3], int *n_safe) {
  int n = 0, ns = 0;
  int opps = has_opponents(S);
  ui packed = S->players[0];
  int row = packed & 127;
  int col = (packed >> 8) & 127;
  int dir = (packed >> 16) & 3;
  for (int move = 0; move < 3; move++) {
    int ndir = (dir + turns[move] + 4) & 3;
    ui ny, nx;
    move_xy(row, col, ndir, &ny, &nx);
    if (S->board[ny][nx])
      continue;
    out[n++] = move;
    if (!opps || !opponent_can_reach(S, (int)ny, (int)nx))
      safe_out[ns++] = move;
  }
  *n_safe = ns;
  return n;
}

static double rollout(State *S, int k) {
  // ROLLOUT_DEPTH==0 means direct heuristic evaluation of the leaf state.
  for (int depth = 0; depth < ROLLOUT_DEPTH; depth++) {
    if (!(S->playern & 1u))
      return 0.0;
    int legal[3], safe[3], nsafe = 0;
    int nlegal = legal_moves_player0(S, legal, safe, &nsafe);
    if (nlegal == 0) {
      S->playern &= ~1u;
      return 0.0;
    }
    int *choices = (nsafe > 0) ? safe : legal;
    int nchoices = (nsafe > 0) ? nsafe : nlegal;
    int move = choices[rand() % nchoices];
    if (!move_player0(S, move))
      return 0.0;
    k++;
  }
  return evaluate_leaf(S, k);
}

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

int choose_mcts_voronoi_move(const State *S) {
  if (!S || !(S->playern & 1u))
    return 0;

  Node *root = new_node(NULL, 0);
  if (!root)
    return 0;

  double deadline = now_ms() + TIME_LIMIT_MS;
  while (now_ms() < deadline) {
    State sim = *S;
    Node *node = root;
    int depth = 0; // number of player-0 moves applied in this branch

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
      depth++;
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
      // Stronger prior: evaluate all 3 child moves once and backpropagate each
      // as a 1-visit heuristic estimate. This gives MCTS immediate guidance
      // (including cut-off value) instead of exploring children in random order.
      for (int i = 0; i < 3; i++) {
        State next = sim;
        Node *child = node->children[i];
        if (!move_player0(&next, child->move)) {
          backpropagate(child, 0.0);
        } else {
          backpropagate(child, evaluate_leaf(&next, depth + 1));
        }
      }
      continue;
    }

    // Fallback if expansion allocation failed.
    backpropagate(node, rollout(&sim, depth));
  }

  // Final choice: evaluate legal root moves with the stronger articulated
  // score (only a few expensive evaluations per turn), and use visit counts as
  // a tiebreaker. After one move, k = 1.
  int best_move = 0;
  int have_choice = 0;
  double best_score = -1.0;
  ui best_sim = 0;

  int legal[3], safe[3], nsafe = 0;
  int nlegal = legal_moves_player0(S, legal, safe, &nsafe);
  int *allowed = (nsafe > 0) ? safe : legal;
  int nallowed = (nsafe > 0) ? nsafe : nlegal;

  for (int i = 0; i < nallowed; i++) {
    int move = allowed[i];
    State next = *S;
    if (!move_player0(&next, move))
      continue;
    double score = evaluate_root_move(&next, 1);
    // Visit count from the tree (if this move was explored).
    ui visits = 0;
    if (has_children(root) && root->children[move])
      visits = root->children[move]->sim;

    if (!have_choice || score > best_score + 1e-9 ||
        (fabs(score - best_score) <= 1e-9 && visits > best_sim)) {
      have_choice = 1;
      best_score = score;
      best_sim = visits;
      best_move = move;
    }
  }

  free_tree(root);
  return nlegal > 0 && have_choice ? best_move : 0;
}
