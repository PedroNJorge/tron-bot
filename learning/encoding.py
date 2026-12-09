"""Two-channel, player-centred inputs for the local/global CNN."""

import numpy as np

DIRECTIONS = {'south': 0, 'west': 1, 'north': 2, 'east': 3}
DY = (1, 0, -1, 0)
DX = (0, -1, 0, 1)


def direction_index(direction):
    return DIRECTIONS[direction] if isinstance(direction, str) else int(direction)


def encode_input(board, position, opponent_heads):
    """Return an NxNx2 float32 array: occupied cells, then all living heads.

    Our head is centred and faces north. Only our own direction is used to
    orient the board. Opponents with row -1 are ignored.
    """
    board = np.asarray(board)
    if board.ndim != 2 or board.shape[0] != board.shape[1] or board.shape[0] == 0:
        raise ValueError('Expected a non-empty square board')

    size = board.shape[0]
    center = size // 2
    row, column = int(position[0]), int(position[1])
    heading = direction_index(position[2])
    right = (heading + 1) % 4
    rows = np.arange(size)[:, None] - center
    columns = np.arange(size)[None, :] - center
    source_rows = (row - rows * DY[heading] + columns * DY[right]) % size
    source_columns = (column - rows * DX[heading] + columns * DX[right]) % size

    inputs = np.zeros((size, size, 2), dtype=np.float32)
    inputs[:, :, 0] = board[source_rows, source_columns] != 0
    inputs[center, center, 1] = 1

    for opponent_row, opponent_column, *_ in opponent_heads:
        if opponent_row == -1:
            continue
        dr = int(opponent_row) - row
        dc = int(opponent_column) - column
        y = (center - dr * DY[heading] - dc * DX[heading]) % size
        x = (center + dr * DY[right] + dc * DX[right]) % size
        inputs[y, x, 1] = 1

    return inputs
