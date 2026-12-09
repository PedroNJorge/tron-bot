"""Hierarchical Voronoi heuristic bot (no learning, no search), stateless.

Once per turn it looks at three Voronoi maps of the board:
  now   everybody where they are;
  cf    counterfactual: us where we are, every opponent still on the cell it came from (that cell is
        its head minus its heading, so no memory is needed). Cells that change owner between cf and
        now were moved by the opponents; cells that change between the previous map and cf were
        moved by us.
Then it follows a priority list:
  0 legal moves only; drop moves another head can enter next turn and moves into a region smaller
    than half of our Voronoi area (if that leaves nothing, relax in that order);
  1 closed pocket (no contested border): hand over to the chambers filler;
  2 a neighbour that is giving cells to us (moving away): go to the nearest border cell of the one
    with the best area / distance;
  3 else a neighbour that is taking cells from us (moving toward us): go to the nearest cell of the
    border where it enters;
  4 else the contested border of the neighbour with the best area / distance;
  the border target is reached by the first move of a shortest path inside our own area (ties go to
  going forward, so we do not zigzag).

Tunables are the constants below. The last decision is kept in `last` for inspection.
"""

import os
from collections import deque

import numpy as np

from agents.chambers_edges_parity import play as fill_play
from conversion import DIRECTIONS

DY = (1, 0, -1, 0)
DX = (0, -1, 0, 1)
TURN = (0, 3, 1)          # forward, left, right added to the heading
MOVES = ("forward", "left", "right")
TIE, FREE, WALL = 250, 251, 255

STRATEGY = os.environ.get("VORONOI_STRATEGY", "hybrid")  # hier | greedy | hybrid
TARGET_BONUS = float(os.environ.get("VORONOI_BONUS", "0.08"))  # hybrid: fraction of our area added to the target move
POCKET_FRACTION = 0.5     # a move must keep a region of at least this fraction of our area
POCKET_MIN, POCKET_MAX = 40, 2000
last = {}


def voronoi(occupied, heads):
    """Owner of every cell: index of the head that reaches it first (TIE if two do, WALL if occupied)."""
    owner = np.full((128, 128), FREE, np.uint8)
    owner[occupied] = WALL
    for index, (row, column) in enumerate(heads):
        owner[row, column] = index
    front = owner < TIE
    while front.any():
        spread = np.where(front, owner, 0).astype(np.int16)
        spread[~front] = -1
        high = np.full((128, 128), -1, np.int16)
        low = np.full((128, 128), 999, np.int16)
        for axis in (0, 1):
            for shift in (-1, 1):
                moved = np.roll(spread, shift, axis)
                high = np.maximum(high, moved)
                low = np.minimum(low, np.where(moved >= 0, moved, 999))
        new = (owner == FREE) & (high >= 0)
        tie = new & (high != low)
        owner[new & ~tie] = high[new & ~tie]
        owner[tie] = TIE
        front = new & ~tie
    return owner


def region_at_least(free, start, need):
    """True when at least `need` free cells are connected to `start` (counting it)."""
    seen = {start}
    queue = deque([start])
    while queue and len(seen) < need:
        y, x = queue.popleft()
        for d in range(4):
            cell = ((y + DY[d]) & 127, (x + DX[d]) & 127)
            if cell not in seen and free[cell]:
                seen.add(cell)
                queue.append(cell)
    return len(seen) >= need


def region_size(free, start, cap):
    seen = {start}
    queue = deque([start])
    while queue and len(seen) < cap:
        y, x = queue.popleft()
        for d in range(4):
            cell = ((y + DY[d]) & 127, (x + DX[d]) & 127)
            if cell not in seen and free[cell]:
                seen.add(cell)
                queue.append(cell)
    return len(seen)


def decide(board, position, opponent_heads, strategy, target_bonus):
    occupied = np.asarray(board) != 0
    free = ~occupied
    y, x, d = int(position[0]), int(position[1]), position[2]
    d = DIRECTIONS[d] if isinstance(d, str) else int(d) & 3
    opponents = []
    for oy, ox, od in opponent_heads:
        od = DIRECTIONS[od] if isinstance(od, str) else int(od) & 3
        opponents.append((int(oy), int(ox), od))

    candidates = []
    for move in range(3):
        nd = (d + TURN[move]) & 3
        cell = ((y + DY[nd]) & 127, (x + DX[nd]) & 127)
        if free[cell]:
            candidates.append((move, cell))
    if not candidates:
        last.update(mode="dead")
        return "forward"
    if len(candidates) == 1:
        last.update(mode="forced")
        return MOVES[candidates[0][0]]

    # three Voronoi maps
    now = voronoi(occupied, [(y, x)] + [(oy, ox) for oy, ox, _ in opponents])
    cf_board = occupied.copy()
    previous = []
    for oy, ox, od in opponents:
        cf_board[oy, ox] = False
        previous.append(((oy - DY[od]) & 127, (ox - DX[od]) & 127))
    cf = voronoi(cf_board, [(y, x)] + previous)
    mine = now == 0
    area = int(mine.sum())
    net = {}
    for i in range(1, len(opponents) + 1):
        gained = int(((cf == i) & mine).sum())
        lost = int(((cf == 0) & (now == i)).sum())
        net[i] = gained - lost

    # our shortest paths, tagged with the first move (forward is seeded first, so it wins ties)
    flat_mine = mine.ravel().tolist()
    flat_owner = now.ravel().tolist()
    tag = [-1] * 16384
    dist = [0] * 16384
    queue = deque()
    for move, (cy, cx) in sorted(candidates, key=lambda c: c[0]):
        cell = cy * 128 + cx
        if tag[cell] < 0:
            tag[cell], dist[cell] = move, 1
            queue.append(cell)
    shares = [0, 0, 0]
    border = {}          # neighbour index (or TIE) -> (distance, cell) of the nearest border cell
    while queue:
        cell = queue.popleft()
        cy, cx = cell >> 7, cell & 127
        shares[tag[cell]] += 1
        for k in range(4):
            nxt = (((cy + DY[k]) & 127) << 7) | ((cx + DX[k]) & 127)
            owner = flat_owner[nxt]
            if owner == WALL or owner == FREE or owner == 0:
                if owner == 0 and tag[nxt] < 0 and flat_mine[nxt]:
                    tag[nxt], dist[nxt] = tag[cell], dist[cell] + 1
                    queue.append(nxt)
                continue
            if owner == TIE:
                # the tie line belongs to the riders on its other side: credit each of them
                ty, tx = nxt >> 7, nxt & 127
                keys = {TIE}
                for kk in range(4):
                    side = flat_owner[(((ty + DY[kk]) & 127) << 7) | ((tx + DX[kk]) & 127)]
                    if 0 < side < TIE:
                        keys.add(side)
            else:
                keys = {owner}               # another rider's cell
            for key in keys:
                if key not in border or dist[cell] < border[key][0]:
                    border[key] = (dist[cell], cell)

    # priority 0: safety
    opp_next = set()
    for oy, ox, od in opponents:
        for move in range(3):
            nd = (od + TURN[move]) & 3
            opp_next.add(((oy + DY[nd]) & 127, (ox + DX[nd]) & 127))
    need = min(POCKET_MAX, max(POCKET_MIN, int(POCKET_FRACTION * area)))
    roomy = [c for c in candidates if region_at_least(free, c[1], need)]
    calm = [c for c in candidates if c[1] not in opp_next]
    safe = [c for c in roomy if c in calm] or roomy or calm or candidates
    safe_moves = {m for m, _ in safe}

    # priority 1: closed pocket
    if not border:
        last.update(mode="fill", area=area)
        return fill_play(board, position, opponent_heads)

    # priorities 2-4: pick a border target
    rivals = {k: v for k, v in border.items() if k != TIE}
    size = {i: int((now == i).sum()) for i in rivals}
    target, mode = None, ""
    giving = [i for i in rivals if net.get(i, 0) > 0]
    taking = [i for i in rivals if net.get(i, 0) < 0]
    if giving:
        best = max(giving, key=lambda i: size[i] / (rivals[i][0] + 1))
        target, mode = rivals[best][1], f"chase {best}"
    elif taking:
        best = max(taking, key=lambda i: -net[i] / (rivals[i][0] + 1))
        target, mode = rivals[best][1], f"contest {best}"
    elif rivals:
        best = max(rivals, key=lambda i: size[i] / (rivals[i][0] + 1))
        target, mode = rivals[best][1], f"border {best}"
    else:
        target, mode = border[TIE][1], "tie border"

    move = tag[target]
    if strategy != "hier":
        after = {}
        for m, cell in safe:
            occ = occupied.copy()
            occ[cell] = True
            heads = [cell]
            for oy, ox, od in opponents:
                step = ((oy + DY[od]) & 127, (ox + DX[od]) & 127)
                if not occ[step]:
                    occ[step] = True
                    heads.append(step)
                else:
                    heads.append((oy, ox))
            after[m] = int((voronoi(occ, heads) == 0).sum())
        bonus = target_bonus * area if strategy == "hybrid" else 0.0
        move = max(after, key=lambda m: (after[m] + (bonus if m == move else 0.0), -m))
        last.update(mode=mode + " " + strategy, area=area, target=(target >> 7, target & 127), after=after, move=move)
        return MOVES[move]
    if move not in safe_moves:
        order = sorted(safe, key=lambda c: (-shares[c[0]], c[0]))
        move = order[0][0]
        mode += " (rerouted)"
    last.update(mode=mode, area=area, target=(target >> 7, target & 127), net=net, move=move)
    return MOVES[move]


def play(board, position, opponent_heads):
    return decide(board, position, opponent_heads, STRATEGY, TARGET_BONUS)
