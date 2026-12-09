"""Tests for theta_0. Run after `make`:  python tests/test_theta0.py"""

import ctypes as ct
import random
import sys
import tempfile
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from arena import grid_starts  # noqa: E402
from gen_theta0 import play_game  # noqa: E402
from learning.encoding import encode_input  # noqa: E402  (the previous encoding)
from learning.features import State, alive, encode, lib, set_move, to_state, view  # noqa: E402
from learning.model import TronNet, make_board, mirror  # noqa: E402

STEP = ((1, 0), (0, -1), (-1, 0), (0, 1))  # south, west, north, east


def midgame(seed, turns):
    random.seed(seed)
    starts = grid_starts()
    state = to_state(np.zeros((128, 128), np.uint8), starts[0], starts[1:])
    for _ in range(turns):
        if not state.playern & 1 or len(alive(state)) < 3:
            break
        moves = {}
        for p in alive(state):
            own = view(state, p)
            moves[p] = lib.choose_chambers_edges_parity_move(ct.byref(own))
        before = State.from_buffer_copy(state)
        for p, m in moves.items():
            set_move(state, p, m)
        lib.state_advance(ct.byref(state))
        if not state.playern & 1:
            return before
    return state


def parts(state, p):
    w = state.players[p]
    return w & 127, w >> 8 & 127, w >> 16 & 3


def bfs(board, start):
    distance = {start: 0}
    queue = deque([start])
    while queue:
        y, x = queue.popleft()
        for dy, dx in STEP:
            n = ((y + dy) % 128, (x + dx) % 128)
            if n not in distance and not board[n]:
                distance[n] = distance[y, x] + 1
                queue.append(n)
    return distance


def reference_features(state):
    board = np.ctypeslib.as_array(state.board).copy() != 0
    y, x, heading = parts(state, 0)
    opponents = [parts(state, p)[:2] for p in alive(state) if p]
    free = int((~board).sum())
    out = np.zeros(12)
    for move, turn in enumerate((0, 3, 1)):
        dy, dx = STEP[(heading + turn) % 4]
        target = ((y + dy) % 128, (x + dx) % 128)
        if board[target]:
            continue
        mine = bfs(board, target)
        blocked = board.copy()
        blocked[target] = True
        mine_blocked = bfs(blocked, target)
        theirs = [bfs(blocked, o) for o in opponents]
        owned = sum(1 for c, d in mine_blocked.items()
                    if c != target and all(d < t.get(c, 10 ** 9) for t in theirs))
        near = any(((target[0] + a) % 128, (target[1] + b) % 128) in opponents for a, b in STEP)
        out[4 * move:4 * move + 4] = 1, len(mine) / free, owned / free, near
    return out


def test_board_matches_previous_encoding():
    for seed in range(4):
        state = midgame(seed, 50 + 120 * seed)
        board = np.ctypeslib.as_array(state.board)
        y, x, d = parts(state, 0)
        old = encode_input(board, (y, x, d), [parts(state, p) for p in alive(state) if p])
        bits, heads, features = encode(state)
        new = make_board(torch.from_numpy(bits)[None], torch.from_numpy(heads)[None])[0].numpy()
        assert np.array_equal(new[0], old[:, :, 0])
        assert np.array_equal(new[1], old[:, :, 1:].sum(2))
        assert abs(features[12] - (len(alive(state)) - 1) / 15) < 1e-6


def test_features_match_brute_force():
    for seed in range(5):
        state = midgame(seed + 20, 40 + 150 * seed)
        got = encode(state)[2]
        assert np.allclose(got[:12], reference_features(state), atol=1e-6), (seed, got[:12], reference_features(state))


def test_mirrored_game_gives_mirrored_input():
    for seed in range(6):
        state = midgame(seed + 40, 100 + 40 * seed)
        flipped = State.from_buffer_copy(state)
        board = np.ctypeslib.as_array(flipped.board)
        board[:] = np.ctypeslib.as_array(state.board)[:, (-np.arange(128)) % 128]
        for p in alive(state):
            y, x, d = parts(state, p)
            flipped.players[p] = y | ((-x) % 128) << 8 | (0, 3, 2, 1)[d] << 16

        def tensors(s):
            bits, heads, features = encode(s)
            return (make_board(torch.from_numpy(bits)[None], torch.from_numpy(heads)[None]),
                    torch.from_numpy(features)[None])

        b, f = tensors(state)
        policy = torch.tensor([[0.1, 0.2, 0.7]])
        mb, mf, mp = mirror(b, f, policy)
        fb, ff = tensors(flipped)
        assert torch.equal(mb, fb)
        assert torch.allclose(mf, ff), (mf, ff)
        assert torch.allclose(mp, torch.tensor([[0.1, 0.7, 0.2]]))


def test_view_swaps_players():
    state = midgame(3, 60)
    other = alive(state)[2]
    out = view(state, other)
    assert out.players[0] == state.players[other] and out.players[other] == state.players[0]
    assert bin(out.playern).count("1") == len(alive(state)) and out.playern & 1


def test_model_shape_and_size():
    net = TronNet()
    p, v = net(torch.zeros(3, 2, 128, 128), torch.zeros(3, 16))
    assert p.shape == (3, 3) and v.shape == (3,)
    assert sum(w.numel() for w in net.parameters()) == 108380


def test_generated_game_file():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "g.npz"
        samples, turns = play_game(1, path, keep=0.5, noise=0.01, max_turns=60)
        z = np.load(path)
        assert samples == len(z["moves"]) > 100 and turns <= 60
        assert set(np.unique(z["moves"])) <= {0, 1, 2} and np.abs(z["values"]).max() <= 1


if __name__ == "__main__":
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            try:
                test()
                print("ok  ", name)
            except AssertionError as error:
                failed += 1
                print("FAIL", name, error)
    sys.exit(1 if failed else 0)
