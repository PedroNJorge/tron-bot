#include "territory_chambers.h"
#include "../engine/evaluation.h"

int choose_chamber_territory_move(const State *state) {
  if (!state || !(state->playern & 1u))
    return 0;

  int positions[MAX_P][2];
  int player_count = 0;
  for (int player = 0; player < MAX_P; player++) {
    if (!(state->playern & (1u << player)))
      continue;
    ui packed = state->players[player];
    positions[player_count][0] = packed & 127;
    positions[player_count][1] = (packed >> 8) & 127;
    player_count++;
  }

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
    positions[0][0] = next_row;
    positions[0][1] = next_column;
    int score = evaluate_chamber_territory(next.board, positions, player_count, 0);
    if (score < 0)
      score = evaluate_reachable_space(next.board, next_row, next_column);
    if (risk < best_risk || (risk == best_risk && score > best_score)) {
      best_risk = risk;
      best_score = score;
      best_move = move;
    }
  }
  return best_move;
}
