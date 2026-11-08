# Greedy opponent: take the free neighbor cell that itself has the most free neighbors.
# No lookahead and no awareness of opponents.

DY = (1, 0, -1, 0)
DX = (0, -1, 0, 1)

def _free(board, y, x):
    """% 128 faz as coordenadas dar a volta: 128 → 0 e -1 → 127"""
    return not board[y % 128][x % 128]

def play(board, position, opponent_heads):
    y, x = int(position[0]), int(position[1])
    best, best_n = 0, -1
    for d in range(4):
        ny, nx = y + DY[d], x + DX[d]
        if not _free(board, ny, nx):
            continue
        n = sum(_free(board, ny + DY[e], nx + DX[e]) for e in range(4))
        if n > best_n:
            best, best_n = d, n
    return best
