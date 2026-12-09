#ifndef ENCODER_H
#define ENCODER_H

#include <stdint.h>

#include "game.h"

#define ENC_BITS (128 * 128 / 8)
#define ENC_HEADS (MAX_P - 1)
#define ENC_FEATURES 16

// Copy of `state` seen by `player`: that player becomes player 0.
void tron_view(const State *state, int player, State *view);

/*
 * Network input for player 0, who must be alive. The board is centred on our
 * head at (64, 64) and rotated so that we face up.
 *
 * occupied  128 x 128 bits, row major, most significant bit first
 * heads     cell index (row * 128 + column) of each living opponent head in the
 *           rotated frame; unused entries are -1
 * features  see the list in encoder.c
 *
 * Uses static buffers: one call at a time per process.
 */
void tron_encode(const State *state, uint8_t occupied[ENC_BITS], int16_t heads[ENC_HEADS],
                 float features[ENC_FEATURES]);

#endif
