#include "chambers_edges_parity.h"
#include "../engine/evaluation.h"
#include <limits.h>
#include <stdlib.h>

#define CELLS (BOARD_SIZE * BOARD_SIZE)

typedef struct {
  int cells, edges, front;
} Score;

static int better(Score a, Score b) {
  return a.cells > b.cells || (a.cells == b.cells && a.edges > b.edges);
}

typedef struct {
  int black, white, edges, front;
} Room;

// Same chamber traversal as territory_chambers, kept separate from that agent.
typedef struct {
  const unsigned char (*board)[BOARD_SIZE];
  int full_rooms;
  unsigned char region[BOARD_SIZE][BOARD_SIZE];
  unsigned char articulation[BOARD_SIZE][BOARD_SIZE];
  unsigned char visited[BOARD_SIZE][BOARD_SIZE];
  int queue[CELLS], distance[CELLS];
  int exits[4 * CELLS], exit_distance[4 * CELLS], exit_edges[4 * CELLS];
  int exit_count;
} Search;

// Explore one room, stopping at its articulation-point doorways.
static Room explore_room(Search *search, int start) {
  Room room = {0};
  int head = 0, tail = 0;
  search->queue[tail++] = start;
  search->visited[start / BOARD_SIZE][start % BOARD_SIZE] = 1;
  search->distance[start] = 0;

  while (head < tail) {
    int cell = search->queue[head++];
    int row = cell / BOARD_SIZE, column = cell % BOARD_SIZE;
    if (!search->board[row][column]) {
      if ((row + column) & 1)
        room.white++;
      else
        room.black++;
    }

    for (int direction = 0; direction < 4; direction++) {
      ui y, x;
      move_xy(row, column, direction, &y, &x);
      if (search->board[y][x])
        continue;
      if (search->region[y][x]) {
        room.front = 1;
        continue;
      }
      // Each free-to-free connection is counted twice.
      if (!search->board[row][column] && !search->articulation[row][column] &&
          !search->articulation[y][x])
        room.edges++;
      if (search->visited[y][x])
        continue;

      int neighbor = y * BOARD_SIZE + x;
      if (search->articulation[row][column] || search->articulation[y][x]) {
        int exit = search->exit_count++;
        search->exits[exit] = neighbor;
        search->exit_distance[exit] = search->distance[cell] + 1;
        search->exit_edges[exit] = search->board[row][column] ? 0 : 2;
      } else {
        search->visited[y][x] = 1;
        search->distance[neighbor] = search->distance[cell] + 1;
        search->queue[tail++] = neighbor;
      }
    }
  }
  return room;
}

// A path alternates black and white cells. Its entrance and exit fix the limit.
static int room_limit(Search *search, Room room, int start, int exit) {
  int row = start / BOARD_SIZE, column = start % BOARD_SIZE;
  int color = (row + column) & 1;
  int occupied = search->board[row][column] != 0;
  int same = (color ? room.white : room.black) + occupied;
  int opposite = color ? room.black : room.white;
  int limit;
  if (exit >= 0 && ((exit / BOARD_SIZE + exit % BOARD_SIZE) & 1) == color) {
    limit = 2 * (same < opposite ? same : opposite);
  } else {
    int end_limit = 2 * same - (exit >= 0);
    limit = 2 * opposite + 1 < end_limit ? 2 * opposite + 1 : end_limit;
  }
  return limit > occupied ? limit - occupied : 0;
}

static Score evaluate_room(Search *search, int start) {
  int first_exit = search->exit_count;
  Room room = explore_room(search, start);
  int last_exit = search->exit_count;
  Score best = {-1, 0, room.front};

  for (int i = first_exit; i < last_exit; i++) {
    int exit = search->exits[i];
    if (search->visited[exit / BOARD_SIZE][exit % BOARD_SIZE])
      continue;

    Score child = evaluate_room(search, exit);
    int crossing = search->exit_distance[i] - 1;
    crossing += search->board[start / BOARD_SIZE][start % BOARD_SIZE] == 0;
    // Preserve the original agent's crossing-only estimate towards a battlefront.
    int cells = child.cells + (child.front && !search->full_rooms
                                  ? crossing : room_limit(search, room, start, exit));
    int edges = child.edges + (child.front ? 2 * crossing : room.edges + search->exit_edges[i]);
    if (cells > best.cells || (cells == best.cells && edges > best.edges))
      best = (Score){cells, edges, room.front || child.front};
  }
  if (best.cells < 0)
    best = (Score){room_limit(search, room, start, -1), room.edges, room.front};
  return best;
}

static Score score_chambers(const unsigned char board[BOARD_SIZE][BOARD_SIZE],
                             const int positions[][2], int player_count, int full_rooms) {
  Score invalid = {-1, 0, 0};
  int owner[BOARD_SIZE][BOARD_SIZE];
  if (voronoi(board, positions, player_count, owner) != 0)
    return invalid;
  Search *search = calloc(1, sizeof(*search));
  if (!search)
    return invalid;
  search->board = board;
  search->full_rooms = full_rooms;
  for (int y = 0; y < BOARD_SIZE; y++)
    for (int x = 0; x < BOARD_SIZE; x++)
      search->region[y][x] = owner[y][x] != 0;

  int row = positions[0][0], column = positions[0][1];
  search->region[row][column] = 1;
  if (find_articulation_points(search->region, row, column, search->articulation) < 0) {
    free(search);
    return invalid;
  }
  Score result = evaluate_room(search, row * BOARD_SIZE + column);
  free(search);
  return result;
}

static Score evaluate_mode(const unsigned char board[BOARD_SIZE][BOARD_SIZE],
                           const int positions[][2], int count, int full_rooms) {
  Score score = score_chambers(board, positions, count, full_rooms);
  if (score.cells < 0)
    score.cells = evaluate_reachable_space(board, positions[0][0], positions[0][1]);
  return score;
}

static int collect_positions(const State *state, int positions[][2]) {
  int player_count = 0;
  for (int player = 0; player < MAX_P; player++) {
    if (!(state->playern & (1u << player)))
      continue;
    positions[player_count][0] = state->players[player] & 127;
    positions[player_count++][1] = (state->players[player] >> 8) & 127;
  }
  return player_count;
}

static ui with_move(ui rider, int move) {
  const int turns[3] = {0, -1, 1};
  int heading = (rider >> 16) & 3;
  return (rider & 0xFFFF) | ((ui)((heading + turns[move] + 4) & 3) << 16);
}

static int choose_chambers_move(const State *state, int full_rooms) {
  if (!state || !(state->playern & 1u))
    return 0;

  int positions[MAX_P][2];
  int player_count = collect_positions(state, positions);
  ui rider = state->players[0];
  int best_move = 0, best_risk = 2;
  Score best = {-1, -1, 0};
  for (int move = 0; move < 3; move++) {
    ui y, x;
    move_xy(rider & 127, (rider >> 8) & 127, with_move(rider, move) >> 16, &y, &x);
    if (state->board[y][x])
      continue;
    int risk = opponent_can_reach(state, y, x);
    if (risk > best_risk)
      continue;

    State next = *state;
    next.board[y][x] = 1;
    positions[0][0] = y;
    positions[0][1] = x;
    Score score = evaluate_mode(next.board, positions, player_count, full_rooms);
    if (risk < best_risk || (risk == best_risk && better(score, best))) {
      best_move = move;
      best_risk = risk;
      best = score;
    }
  }
  return best_move;
}

// Score of the position as it stands (our head already on the board): parity-adjusted chamber
// cells we can still fill, and the free-edge tie-break through *edges (may be NULL).
// Used by the minimax agent's endgame filler (agents/minimax/fill.h).
int chambers_edges_parity_score(const State *state, int *edges) {
  int positions[MAX_P][2], player_count = 0;
  for (int player = 0; player < MAX_P; player++) {
    if (!(state->playern & (1u << player)))
      continue;
    positions[player_count][0] = state->players[player] & 127;
    positions[player_count++][1] = (state->players[player] >> 8) & 127;
  }
  Score score = score_chambers(state->board, positions, player_count, 0);
  if (score.cells < 0) {
    score.cells = evaluate_reachable_space(state->board, positions[0][0], positions[0][1]);
    score.edges = 0;
  }
  if (edges)
    *edges = score.edges;
  return score.cells;
}
int choose_chambers_edges_parity_move(const State *state) {
  return choose_chambers_move(state, 0);
}

int choose_chambers_full_rooms_move(const State *state) {
  return choose_chambers_move(state, 1);
}

static unsigned free_moves(const State *state, int player) {
  ui rider = state->players[player];
  unsigned moves = 0;
  for (int move = 0; move < 3; move++) {
    ui y, x;
    move_xy(rider & 127, (rider >> 8) & 127, with_move(rider, move) >> 16, &y, &x);
    if (!state->board[y][x])
      moves |= 1u << move;
  }
  return moves;
}

static int closest_opponents(const State *state, int limit, int opponents[MAX_P]) {
  int row = state->players[0] & 127, column = (state->players[0] >> 8) & 127;
  int distances[MAX_P];
  int count = 0;
  for (int player = 1; player < MAX_P; player++) {
    if (!(state->playern & (1u << player)))
      continue;
    int dy = abs((int)(state->players[player] & 127) - row);
    int dx = abs((int)((state->players[player] >> 8) & 127) - column);
    int wrapped = (dy > BOARD_SIZE / 2 ? BOARD_SIZE - dy : dy) +
                  (dx > BOARD_SIZE / 2 ? BOARD_SIZE - dx : dx);
    int index = count;
    while (index > 0 && wrapped < distances[index - 1])
      index--;
    if (index == limit)
      continue;
    if (count < limit)
      count++;
    for (int i = count - 1; i > index; i--) {
      opponents[i] = opponents[i - 1];
      distances[i] = distances[i - 1];
    }
    opponents[index] = player;
    distances[index] = wrapped;
  }
  return count;
}

static void predict_other_moves(State *predicted, const State *state, unsigned branched) {
  State view = *state;
  for (int player = 1; player < MAX_P; player++) {
    if (!(state->playern & ~branched & (1u << player)))
      continue;
    unsigned moves = free_moves(state, player);
    int move = moves ? __builtin_ctz(moves) : 0;
    if (moves & (moves - 1)) {
      // The chamber agent plays seat 0. Both swapped riders are alive.
      view.players[0] = state->players[player];
      view.players[player] = state->players[0];
      move = choose_chambers_edges_parity_move(&view);
      view.players[player] = state->players[player];
    }
    predicted->players[player] = with_move(state->players[player], move);
  }
}

typedef struct {
  int player;
  unsigned count;
  ui moves[3];
} OpponentReplies;

static Score minimax(const State *state, int depth, int n_opponents, int full_rooms,
                      Score alpha, Score beta, int *best_move) {
  if (depth == 0) {
    int positions[MAX_P][2];
    int count = collect_positions(state, positions);
    return evaluate_mode(state->board, positions, count, full_rooms);
  }

  int opponents[MAX_P];
  int count = closest_opponents(state, n_opponents, opponents);
  OpponentReplies replies[MAX_P];
  unsigned branched = 0;
  unsigned joint_count = 1;
  for (int i = 0; i < count; i++) {
    int player = opponents[i];
    branched |= 1u << player;
    OpponentReplies *options = &replies[i];
    options->player = player;
    options->count = 0;
    unsigned moves = free_moves(state, player);
    // Trapped riders go forward so the engine resolves their death this turn.
    if (!moves)
      moves = 1u;
    for (int move = 0; move < 3; move++)
      if (moves & (1u << move))
        options->moves[options->count++] = with_move(state->players[player], move);
    joint_count *= options->count;
  }

  State predicted = *state;
  predict_other_moves(&predicted, state, branched);
  unsigned moves = free_moves(state, 0);
  if (!moves)
    moves = 1u;

  Score best = {INT_MIN, 0, 0};
  for (int move = 0; move < 3; move++) {
    if (!(moves & (1u << move)))
      continue;
    Score worst = {INT_MAX, 0, 0};
    for (unsigned joint = 0; joint < joint_count; joint++) {
      State next = predicted;
      next.players[0] = with_move(next.players[0], move);
      // The nearest rider's reply varies first.
      unsigned index = joint;
      for (int i = 0; i < count; i++) {
        const OpponentReplies *options = &replies[i];
        next.players[options->player] = options->moves[index % options->count];
        index /= options->count;
      }
      state_advance(&next);

      Score score;
      if (!(next.playern & 1u)) {
        int survivors = __builtin_popcount(next.playern);
        int deaths = __builtin_popcount(state->playern & ~next.playern);
        // A crash scores better if we outlasted more riders. Ties share rank.
        score = (Score){-2 * survivors - deaths, 0, 0};
      } else if (next.playern == 1u) {
        score = (Score){CELLS + 1, 0, 0};
      } else {
        Score reply_beta = better(beta, worst) ? worst : beta;
        score = minimax(&next, depth - 1, n_opponents, full_rooms, alpha, reply_beta, NULL);
      }
      if (better(worst, score))
        worst = score;
      // Another reply can only lower this move's score.
      if (!better(worst, alpha))
        break;
    }
    if (better(worst, best)) {
      best = worst;
      if (best_move)
        *best_move = move;
    }
    if (better(best, alpha))
      alpha = best;
    if (!better(beta, alpha))
      break;
  }
  return best;
}

int choose_chambers_minimax_move_mode(const State *state, int depth, int n_opponents,
                                    int full_rooms) {
  if (!state || !(state->playern & 1u))
    return 0;
  unsigned moves = free_moves(state, 0);
  if (!(moves & (moves - 1)))
    return moves ? __builtin_ctz(moves) : 0;
  if (depth <= 0 || n_opponents <= 0 || state->playern == 1u)
    return choose_chambers_move(state, full_rooms);

  int move = 0;
  minimax(state, depth, n_opponents, full_rooms,
          (Score){INT_MIN, 0, 0}, (Score){INT_MAX, 0, 0}, &move);
  return move;
}

int choose_chambers_minimax_move_with_opponents(const State *state, int depth, int n_opponents) {
  return choose_chambers_minimax_move_mode(state, depth, n_opponents, 0);
}

int choose_chambers_minimax_move(const State *state, int depth) {
  return choose_chambers_minimax_move_with_opponents(state, depth, 1);
}
