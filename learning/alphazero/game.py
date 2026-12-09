"""Simultaneous 17-player Tron interface backed by the existing C engine."""

import ctypes as ct
import operator
from pathlib import Path

import numpy as np

from conversion import State
from learning.encoding import encode_input

PLAYERS = 17
TURNS = (0, -1, 1)

lib = ct.CDLL(str(Path(__file__).resolve().parents[2] / 'libtron.so'))
lib.init_state.argtypes = [ct.POINTER(State)]
lib.init_state.restype = None
lib.insert_playern.argtypes = [ct.POINTER(State), ct.c_int, ct.c_int, ct.c_int, ct.c_int]
lib.insert_playern.restype = None
lib.state_setup.argtypes = [ct.POINTER(State)]
lib.state_setup.restype = None
lib.move_xy_size.argtypes = [
    ct.c_uint, ct.c_uint, ct.c_uint, ct.c_uint,
    ct.POINTER(ct.c_uint), ct.POINTER(ct.c_uint),
]
lib.move_xy_size.restype = ct.c_int
lib.state_advance_size.argtypes = [ct.POINTER(State), ct.c_uint]
lib.state_advance_size.restype = ct.c_int


def _parts(word):
    return word & 127, (word >> 8) & 127, (word >> 16) & 3


class TronGame:
    def __init__(self, size=128, seed=None):
        size = operator.index(size)
        if size not in (32, 64, 128):
            raise ValueError('Expected board size 32, 64 or 128')
        self.size = size
        self.rng = np.random.default_rng(seed)

    def getInitBoard(self):
        state = State()
        lib.init_state(ct.byref(state))
        board = np.ctypeslib.as_array(state.board)
        board[self.size:, :] = 1
        board[:, self.size:] = 1
        cells = self.rng.choice(self.size * self.size, PLAYERS, replace=False)
        for player, cell in enumerate(cells):
            lib.insert_playern(
                ct.byref(state), int(cell % self.size), int(cell // self.size),
                int(self.rng.integers(4)), player,
            )
        lib.state_setup(ct.byref(state))
        return state

    def getBoardSize(self):
        return (self.size, self.size)

    def getActionSize(self):
        return 3

    def getPlayers(self, state):
        if state.playern >> PLAYERS:
            raise ValueError('Expected player indices from 0 to 16')
        return [player for player in range(PLAYERS) if state.playern & (1 << player)]

    def getNextState(self, state, actions):
        """Apply actions[player] (forward=0, left=1, right=2) simultaneously."""
        next_state = State.from_buffer_copy(state)
        for player in self.getPlayers(state):
            action = operator.index(actions[player])
            if action not in (0, 1, 2):
                raise ValueError('Expected forward=0, left=1 or right=2')
            heading = (state.players[player] >> 16) & 3
            direction = (heading + TURNS[action]) % 4
            next_state.players[player] = (
                (state.players[player] & ~(3 << 16)) | (direction << 16)
            )

        if lib.state_advance_size(ct.byref(next_state), self.size) != 0:
            raise ValueError('Invalid state for this board size')
        return next_state

    def getValidMoves(self, state, player):
        player = operator.index(player)
        if not 0 <= player < PLAYERS:
            raise ValueError('Expected a player index from 0 to 16')
        valid = np.zeros(3, dtype=np.int8)
        if not state.playern & (1 << player):
            return valid

        row, column, heading = _parts(state.players[player])
        y, x = ct.c_uint(), ct.c_uint()
        for action, turn in enumerate(TURNS):
            direction = (heading + turn) % 4
            if lib.move_xy_size(row, column, direction, self.size, ct.byref(y), ct.byref(x)) != 0:
                raise ValueError('Invalid player position for this board size')
            valid[action] = state.board[y.value][x.value] == 0

        # Let C resolve the forced death when every destination is blocked.
        if not valid.any():
            valid[0] = 1
        return valid

    def getGameEnded(self, state):
        return state.playern.bit_count() <= 1

    def getCanonicalForm(self, state, player):
        players = self.getPlayers(state)
        if player not in players:
            raise ValueError('Cannot encode a dead player')
        board = np.ctypeslib.as_array(state.board)[:self.size, :self.size]
        position = _parts(state.players[player])
        opponents = [_parts(state.players[other]) for other in players if other != player]
        return encode_input(board, position, opponents)

    def getRewards(self, state, next_state):
        """Return fixed rank values for newly dead players and the final survivor."""
        if next_state.playern & ~state.playern:
            raise ValueError('A transition cannot revive players')
        dead = state.playern & ~next_state.playern
        survivors = next_state.playern.bit_count()
        rewards = {}
        if dead:
            rank = survivors + (dead.bit_count() + 1) / 2
            value = 1 - 2 * (rank - 1) / (PLAYERS - 1)
            rewards = {player: value for player in self.getPlayers(state) if dead & (1 << player)}
        if survivors == 1:
            rewards[self.getPlayers(next_state)[0]] = 1.0
        return rewards

    def stringRepresentation(self, state):
        return bytes([self.size]) + bytes(state)
