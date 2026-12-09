"""Fit the opponent rule (RULE_W in agents/mcts.c) on tournament transcripts.

    python tools/fit_rule.py path/to/transcripts [--keep 0.05] [--exclude TronAI]

Every transcript is replayed with the C simulator. At each turn, each living rider is one
example: the free moves it had, and the one it chose. Each free move gets 9 features; the rule
is p(move) = softmax over the free moves of w . features, and w maximises the likelihood of the
chosen moves (conditional logit). The result prints in the order of RULE_W.
"""

import argparse
import ctypes as ct
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from gen_from_transcripts import parse  # noqa: E402
from learning.features import TURN, alive, lib, set_move, to_state  # noqa: E402

DY, DX = (1, 0, -1, 0), (0, -1, 0, 1)
NAMES = ["forward", "left", "blocked==1", "blocked==2", "blocked==3", "diagonal/4",
         "rider can enter", "space/64", "space<64"]


def flood(board, y, x):
    """Free cells connected to (y, x), counting it, up to 64."""
    seen = {(y, x)}
    queue = [(y, x)]
    for cy, cx in queue:
        if len(queue) >= 64:
            break
        for d in range(4):
            ny, nx = (cy + DY[d]) & 127, (cx + DX[d]) & 127
            if not board[ny, nx] and (ny, nx) not in seen:
                seen.add((ny, nx))
                queue.append((ny, nx))
    return min(len(queue), 64)


def decision(board, word, reach):
    """Feature rows of the free moves (move indices, features)."""
    row, col, heading = word & 127, word >> 8 & 127, word >> 16 & 3
    moves, rows = [], []
    for move in range(3):
        d = (heading + TURN[move]) & 3
        y, x = (row + DY[d]) & 127, (col + DX[d]) & 127
        if board[y, x]:
            continue
        blocked = -1  # the cell we come from is always occupied
        for k in range(4):
            blocked += bool(board[(y + DY[k]) & 127, (x + DX[k]) & 127])
        diagonal = sum(bool(board[(y + u) & 127, (x + v) & 127]) for u in (-1, 1) for v in (-1, 1))
        space = flood(board, y, x)
        rows.append([move == 0, move == 1, blocked == 1, blocked == 2, blocked == 3,
                     diagonal / 4, reach.get((y, x), 0) >= 2, space / 64, space < 64])
        moves.append(move)
    return moves, rows


def collect(path, keep, exclude, rng, examples):
    parsed = parse(path)
    if parsed is None:
        return
    names, starts, turns = parsed
    state = to_state(np.zeros((128, 128), np.uint8), starts[0], starts[1:])
    for turn in sorted(turns):
        living = alive(state)
        if {names[i] for i in living} != set(turns[turn]):
            return  # replay disagrees with the transcript
        board = np.ctypeslib.as_array(state.board)
        reach = {}
        for i in living:
            word = state.players[i]
            for move in range(3):
                d = ((word >> 16 & 3) + TURN[move]) & 3
                cell = ((word & 127) + DY[d]) & 127, ((word >> 8 & 127) + DX[d]) & 127
                reach[cell] = reach.get(cell, 0) + 1
        for i in living:
            if names[i] in exclude or rng.random() > keep:
                continue
            moves, rows = decision(board, state.players[i], reach)
            chosen = turns[turn][names[i]]
            if len(moves) >= 2 and chosen in moves:
                examples.append((np.array(rows, float), moves.index(chosen)))
        for i in living:
            set_move(state, i, turns[turn][names[i]])
        lib.state_advance(ct.byref(state))


L2 = 1e-4  # tiny ridge: keeps rarely-seen features finite


def fit(examples):
    # pad to 3 rows; absent moves get -inf logits
    n = len(examples)
    X = np.zeros((n, 3, 9))
    mask = np.zeros((n, 3), bool)
    y = np.zeros(n, int)
    for k, (rows, chosen) in enumerate(examples):
        X[k, : len(rows)] = rows
        mask[k, : len(rows)] = True
        y[k] = chosen

    def nll(w):
        z = np.where(mask, X @ w, -1e9)
        z -= z.max(1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(1, keepdims=True))
        p = np.exp(logp) * mask
        grad = -(X[np.arange(n), y] - (p[:, :, None] * X).sum(1)).sum(0) / n
        return -logp[np.arange(n), y].mean() + 0.5 * L2 * (w @ w), grad + L2 * w

    result = minimize(nll, np.zeros(9), jac=True, method="L-BFGS-B")
    z = np.where(mask, X @ result.x, -1e9)
    top1 = (z.argmax(1) == y).mean()
    uniform = np.log(mask.sum(1)).mean()
    nll_only = -np.mean((z - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)) - z.max(1, keepdims=True))[np.arange(n), y])
    return result.x, nll_only, uniform, top1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--keep", type=float, default=0.05)
    parser.add_argument("--exclude", nargs="*", default=[])
    args = parser.parse_args()
    rng, examples = np.random.default_rng(0), []
    files = sorted(Path(args.folder).rglob("*.txt"))
    for number, path in enumerate(files):
        collect(path, args.keep, set(args.exclude), rng, examples)
        print(f"\r{number + 1}/{len(files)} files, {len(examples)} decisions", end="", flush=True)
    w, nll, uniform, top1 = fit(examples)
    print(f"\nnll {nll:.3f} (uniform {uniform:.3f}), top-1 {top1:.1%}")
    for name, value in zip(NAMES, w):
        print(f"{name:>16} {value:+.4f}")


if __name__ == "__main__":
    main()
