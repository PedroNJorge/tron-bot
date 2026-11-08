import random
from agents.moves import possible_moves

DY = (1, 0, -1, 0)
DX = (0, -1, 0, 1)

def play(board, position, opponent_heads):
    y, x = int(position[0]), int(position[1])
    legal = []

    for move, direction in possible_moves(position):
        ny = (y + DY[direction]) % 128
        nx = (x + DX[direction]) % 128
        if not board[ny][nx]:
            legal.append(move)

    return random.choice(legal) if legal else "forward"
