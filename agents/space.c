#include "space.h"
#include "../engine/evaluation.h"

int choose_space_move(const State *state) {
  if (!state || !(state->playern & 1u))
    return 0;

  const int turns[3] = {0, -1, 1};
  ui packed = state->players[0];
  ui row = packed & 127, column = (packed >> 8) & 127;
  int heading = (packed >> 16) & 3;
  int best_move = 0, best_score = -1, best_risk = 2;

  for (int move = 0; move < 3; move++) {
    int direction = (heading + turns[move] + 4) & 3;
    ui next_row, next_column;
    move_xy(row, column, direction, &next_row, &next_column);
    if (state->board[next_row][next_column])
      continue;

    int risk = opponent_can_reach(state, next_row, next_column);
    if (risk > best_risk)
      continue;

    State next = *state;
    next.players[0] = next_row | (next_column << 8) | ((ui)direction << 16);
    next.board[next_row][next_column] = 1;
    int score = evaluate_reachable_space(next.board, next_row, next_column);
    if (risk < best_risk || (risk == best_risk && score > best_score)) {
      best_risk = risk;
      best_score = score;
      best_move = move;
    }
  }

  return best_move;
}
