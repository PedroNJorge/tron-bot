import ctypes as ct
import numpy as np

MAX_P = 20
DIRECTIONS = {"south": 0, "west": 1, "north": 2, "east": 3}

class State(ct.Structure):
    _fields_ = [
        ("board", (ct.c_ubyte * 128) * 128),
        ("players", ct.c_uint * MAX_P),
        ("playern", ct.c_uint),
    ]

def to_state(board, position, opponent_heads):
    if board.shape != (128, 128):
        raise ValueError("Expected a 128×128 board")

    heads = [position, *opponent_heads]
    if len(heads) > MAX_P:
        raise ValueError(f"Maximum of {MAX_P} players")

    state = State()

    # Copia o tabuleiro para a memória da struct.
    np.ctypeslib.as_array(state.board)[:] = board

    # Nós somos o jogador 0.
    for i, (row, column, direction) in enumerate(heads):
        if isinstance(direction, str):
            d = DIRECTIONS[direction]
        else:
            d = int(direction) & 3
        state.players[i] = row | (column << 8) | (d << 16)

    # Um bit por jogador vivo.
    #1 << 3         → 00001000
    #(1 << 3) - 1   → 00000111
    state.playern = (1 << len(heads)) - 1

    # Mark each head's cell as blocked. This is what state_setup() does in G.c
    # Without it, a player could walk back onto its own spawn cell for free, because state_advance only paints the cell a player moves *into*, never the one it leaves.
    for row, column, _ in heads:
        state.board[row][column] = 1

    return state