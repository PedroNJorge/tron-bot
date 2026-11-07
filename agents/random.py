import random

DY = (1, 0, -1, 0)
DX = (0, -1, 0, 1)

def play(board, position, opponent_heads):
    y, x = int(position[0]), int(position[1])
    legal = []
    for d in range(4):
        ny = (y + DY[d]) & 127
        nx = (x + DX[d]) & 127
        if not board[ny][nx]:
            legal.append(d)
    return random.choice(legal) if legal else 0