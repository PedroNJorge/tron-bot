import ctypes as ct
import sys
import time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from conversion import State, to_state
import random

N = 128
MAX_P = 20
LIB = Path(__file__).resolve().parent.parent / "libtron.so"

lib = ct.CDLL(str(LIB))
lib.state_advance.argtypes = [ct.POINTER(State)]
lib.state_advance.restype  = None

DIR_NAMES = ("south", "west", "north", "east")   # matches DIRECTIONS

# Low-level helpers
def _board_view(state):
    """Read-only (in practice) numpy view over State.board.

    Uses from_address + as_array so it works regardless of how numpy
    handles nested ctypes arrays across versions. Shares memory with
    the C struct — agents must not write to it.
    """
    buf_t = ct.c_ubyte * (N * N)
    buf = buf_t.from_address(ct.addressof(state.board))
    return np.ctypeslib.as_array(buf).reshape(N, N)

def _parts(word):
    return word & 127, (word >> 8) & 127, (word >> 16) & 3

def _set_dir(state, i, d):
    state.players[i] = (state.players[i] & ~(3 << 16)) | ((d & 3) << 16)

def _alive(state):
    mask = state.playern
    return [i for i in range(MAX_P) if mask & (1 << i)]

def _resolve(move, cur_dir):
    """Accept int 0-3, or 'forward'/'left'/'right', or a direction name."""
    if isinstance(move, str):
        m = move.lower()
        if m == "forward": return cur_dir
        if m == "left":    return (cur_dir + 3) & 3   # -1 mod 4
        if m == "right":   return (cur_dir + 1) & 3
        if m in DIR_NAMES: return DIR_NAMES.index(m)
        raise ValueError(f"unknown move {move!r}")
    return int(move) & 3

# Game construction and stepping
def default_starts(n): # Starts each agent at a random position. Later, add a guarentee of equidistance between agents
    if n <= 0:
        return []
    if n > MAX_P:
        raise ValueError(f"at most MAX_P={MAX_P} agents, got {n}")

    cells = random.sample(range(N * N), n)          # distinct cells on the torus
    return [(c // N, c % N, random.randrange(4)) for c in cells]

def new_state(starts):
    empty = np.zeros((N, N), dtype=np.uint8)
    return to_state(empty, starts[0], starts[1:])

def step(state, agents, timings=None):
    """Advance one turn. Agents all see the same pre-move snapshot.

    Returns the list of players that died this turn.
    """
    alive_before = _alive(state)
    #this reads the C board as a uint8 numpy view.
    board = _board_view(state)
    snaps = {i: _parts(state.players[i]) for i in alive_before}

    for i in alive_before:
        #so we need to convert back to int64 for compatibility with the game engine of the professor
        board_arg = board.astype(np.int64, copy=True)
        y, x, d = snaps[i]
        pos = (y, x, DIR_NAMES[d])
        opps = [
            (oy, ox, DIR_NAMES[od])
            for j, (oy, ox, od) in snaps.items()
            if j != i
        ]

        t0 = time.perf_counter()
        move = agents[i](board_arg, pos, opps)
        if timings is not None:
            timings.setdefault(i, []).append(time.perf_counter() - t0)

        _set_dir(state, i, _resolve(move, d))

    lib.state_advance(ct.byref(state))
    alive_after = set(_alive(state))
    return [i for i in alive_before if i not in alive_after]

def play_game(agents, starts=None, max_turns=3000, timings=None, on_turn=None):
    """Play one game. Returns (alive_players, turns, state)."""
    starts = starts or default_starts(len(agents))
    state = new_state(starts)
    turns = 0

    while turns < max_turns and bin(state.playern).count("1") > 1:
        dead = step(state, agents, timings=timings)
        turns += 1
        if on_turn is not None:
            if on_turn(turns, state, dead):
                break

    return _alive(state), turns, state


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agents"))
    from agents.greedy import play as greedy_play
    from agents.baseline import play as baseline_play

    # greedy vs greedy works out of the box. To swap in baseline.py,
    # apply the one-line `for oy, ox, _ in opponent_heads` fix first.
    agents = [greedy_play, baseline_play]

    t0 = time.perf_counter()
    alive, turns, _ = play_game(agents)
    dt = time.perf_counter() - t0
    print(f"Survivors: {alive}  turns: {turns}  elapsed: {dt:.2f}s")
