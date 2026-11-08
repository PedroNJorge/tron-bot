# Baseline Tron agent: one-step lookahead + Voronoi (flood-fill territory) heuristic.
from agents.moves import possible_moves
import time

N = 128
DY = (1, 0, -1, 0)
DX = (0, -1, 0, 1)
TIME_LIMIT = 0.8
# For each cell, store its four neighbors, including across board edges.
NEIGHBORS = [
    (
        ((y + 1) % N) * N + x,  # south
        y * N + (x - 1) % N,    # west
        ((y - 1) % N) * N + x,  # north
        y * N + (x + 1) % N,    # east
    )
    for y in range(N)
    for x in range(N)
]

def _flatten(board):
    # Store the board in one row, with one byte per cell.
    return bytearray(board.astype("uint8").tobytes())

def _voronoi(flat, me, opps):
    """Territory score after I have moved to `me`: my cells - opponents' cells.
    Multi-source BFS in rounds. Opponents expand first each round, since it is
    their turn right after my move. A cell belongs to whoever reaches it first.
    """
    seen = bytearray(flat)
    seen[me] = 1
    mine = [me]
    theirs = []
    for o in opps:
        seen[o] = 1
        theirs.append(o)
    a = 1
    b = 0
    while mine or theirs:
        new = []
        for c in theirs:
            for n in NEIGHBORS[c]:
                if not seen[n]:
                    seen[n] = 1
                    new.append(n)
        b += len(new)
        theirs = new
        new = []
        for c in mine:
            for n in NEIGHBORS[c]:
                if not seen[n]:
                    seen[n] = 1
                    new.append(n)
        a += len(new)
        mine = new
    return a - b

def play(board, position, opponent_heads):
    t0 = time.perf_counter()
    flat = _flatten(board)

    y, x = int(position[0]), int(position[1])
    head = y * N + x
    opps = [int(oy) * N + int(ox) for oy, ox, _ in opponent_heads]

    legal = []
    for move, direction in possible_moves(position):
        nxt = NEIGHBORS[head][direction]
        if not flat[nxt]:
            legal.append((move, nxt))

    if not legal:
        return "forward"
    if len(legal) == 1:
        return legal[0][0]

    def free_neighbors(cell):
        return sum(1 for n in NEIGHBORS[cell] if not flat[n])

    best = max(legal, key=lambda m: free_neighbors(m[1]))[0]
    best_score = float("-inf")

    for move, nxt in legal:
        if time.perf_counter() - t0 > TIME_LIMIT:
            break

        score = _voronoi(flat, nxt, opps) + 0.01 * free_neighbors(nxt)
        if score > best_score:
            best, best_score = move, score

    return best
