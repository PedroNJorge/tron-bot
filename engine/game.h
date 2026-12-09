#ifndef GAME_H
#define GAME_H

typedef unsigned char uc;
typedef unsigned short us;
typedef unsigned int ui;
typedef unsigned long long ull;

#define MAX_P 20

typedef struct state {
  uc board[128][128];
  ui players[MAX_P];
  ui playern;
} State;

void move_xy(ui y, ui x, ui dir, ui *ny, ui *nx);
void state_advance(State *state);

// Sized variants accept 32, 64 or 128. Return 0 on success, -1 on invalid input.
int move_xy_size(ui y, ui x, ui dir, ui size, ui *ny, ui *nx);
int state_advance_size(State *state, ui size);

#endif
