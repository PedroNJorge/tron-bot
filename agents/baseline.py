# Baseline Tron agent: one-step lookahead + Voronoi (flood-fill territory) heuristic.

import time

N = 128
W = N + 2  # padded width: a ring of blocked cells around the board
DY = (1, 0, -1, 0)
DX = (0, -1, 0, 1)
STEP = tuple(DY[d] * W + DX[d] for d in range(4))
TIME_LIMIT = 0.8

def _pad(board):
    """Flat bytearray of size W*W with a blocked border; nonzero = blocked."""
    #bytearray: 1 byte per cell
    flat = bytearray(b"\x01") * (W * W)
    for y in range(N):
        start = (y + 1) * W + 1
        # flat[start:start + N] = bytes(board[y])
        # Each row has 128 cells. With int64, bytes(board[y]) gives 1024 bytes.( for the competition the array is int64)
        # Convert to uint8 so the row fits in the 128 bytes.
        flat[start:start + N] = board[y].astype("uint8").tobytes()
    return flat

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
            for s in STEP:
                n = c + s
                if not seen[n]:
                    seen[n] = 1
                    new.append(n)
        b += len(new)
        theirs = new
        new = []
        for c in mine:
            for s in STEP:
                n = c + s
                if not seen[n]:
                    seen[n] = 1
                    new.append(n)
        a += len(new)
        mine = new
    return a - b

def play(board, position, opponent_heads):
    t0 = time.perf_counter()
    flat = _pad(board)
    y, x = int(position[0]), int(position[1])
    head = (y + 1) * W + (x + 1)
    opps = [(int(oy) + 1) * W + int(ox) + 1 for oy, ox, _ in opponent_heads]

    legal = [(d, head + STEP[d]) for d in range(4) if not flat[head + STEP[d]]]
    if not legal:
        return 0
    if len(legal) == 1:
        return legal[0][0]

    def free_neighbors(c):
        return sum(1 for s in STEP if not flat[c + s])

    best = max(legal, key=lambda m: free_neighbors(m[1]))[0]
    best_score = float("-inf")

    for d, nxt in legal:
        if time.perf_counter() - t0 > TIME_LIMIT:
            break
        score = _voronoi(flat, nxt, opps) + 0.01 * free_neighbors(nxt)
        if score > best_score:
            best, best_score = d, score
    return best
