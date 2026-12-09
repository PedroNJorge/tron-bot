"""Tests for the open-loop MCTS. Run after `make`:  python tests/test_mcts.py"""

import ctypes as ct
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from conversion import State, to_state  # noqa: E402
from runner import new_state, step, _alive, _parts  # noqa: E402

lib = ct.CDLL(str(ROOT / "libtron.so"))
P = ct.POINTER
F3, I3 = ct.c_float * 3, ct.c_int * 3
IP = ct.c_int * 20


def sig(name, restype, *argtypes):
    f = getattr(lib, name)
    f.restype, f.argtypes = restype, list(argtypes)


sig("mcts_create", ct.c_void_p, ct.c_int, ct.c_float, ct.c_uint64, ct.c_int)
sig("mcts_destroy", None, ct.c_void_p)
sig("mcts_reset", None, ct.c_void_p, P(State))
sig("mcts_select", ct.c_int, ct.c_void_p, P(State))
sig("mcts_backup", None, ct.c_void_p, P(ct.c_float), ct.c_float)
sig("mcts_run", ct.c_int, ct.c_void_p, ct.c_int, ct.c_int)
sig("mcts_best_move", ct.c_int, ct.c_void_p)
sig("mcts_set_opponents", None, ct.c_void_p, ct.c_int)
sig("mcts_rule_probs", ct.c_int, P(State), ct.c_int, P(ct.c_float))
sig("mcts_root_stats", None, ct.c_void_p, P(ct.c_int), P(ct.c_int), P(ct.c_float))
sig("mcts_node_count", ct.c_int, ct.c_void_p)
sig("mcts_inconsistent_stats", ct.c_int, ct.c_void_p)
sig("mcts_max_depth", ct.c_int, ct.c_void_p)
sig("mcts_death_value", ct.c_float, ct.c_int, ct.c_int, ct.c_int)
sig("choose_mcts_move", ct.c_int, P(State), ct.c_int)

FORWARD, LEFT, RIGHT = 0, 1, 2


UNIFORM, FITTED = 0, 1


def search(state, sims=3000, seed=1, nodes=100000, c=2.0, model=UNIFORM):
    # Most tests are about the search itself and use the simplest opponents.
    tree = lib.mcts_create(nodes, c, seed, 16)
    lib.mcts_set_opponents(tree, model)
    lib.mcts_reset(tree, ct.byref(state))
    done = lib.mcts_run(tree, 0, sims)
    n, m, q = I3(), I3(), F3()
    lib.mcts_root_stats(tree, n, m, q)
    result = dict(sims=done, move=lib.mcts_best_move(tree), n=list(n), m=list(m), q=list(q),
                  nodes=lib.mcts_node_count(tree), depth=lib.mcts_max_depth(tree),
                  inconsistent=lib.mcts_inconsistent_stats(tree))
    lib.mcts_destroy(tree)
    return result


def make(blocked, me=(64, 64, "north"), opponents=((10, 10, "north"),)):
    board = np.zeros((128, 128), np.int64)
    for y, x in blocked:
        board[y % 128, x % 128] = 1
    return to_state(board, me, list(opponents))


def midgame(seed, turns):
    random.seed(seed)
    state = new_state([(random.randrange(128), random.randrange(128), random.randrange(4))
                       for _ in range(16)])
    from agents.space import play
    for _ in range(turns):
        if len(_alive(state)) < 3 or not state.playern & 1:
            break
        step(state, [play] * 20)
    return state


def test_only_free_move_is_chosen():
    for free, cell in ((FORWARD, (63, 64)), (LEFT, (64, 63)), (RIGHT, (64, 65))):
        others = [c for c in ((63, 64), (64, 63), (64, 65)) if c != cell]
        state = make(others)
        assert search(state, 300)["move"] == free
        assert lib.choose_mcts_move(ct.byref(state), 20) == free


def test_no_free_move_does_not_crash():
    state = make([(63, 64), (64, 63), (64, 65)])
    r = search(state, 100)
    # One opponent survives us, so we finish second of 16.
    assert r["move"] == FORWARD and abs(r["q"][0] - (1 - 2 / 15)) < 1e-5, r
    assert lib.choose_mcts_move(ct.byref(state), 20) == FORWARD


def test_avoids_head_on_risk():
    # An opponent two cells ahead, facing us, can also enter the cell in front.
    # Fourteen distant riders make dying here cost many ranks. (With only two
    # riders a head-on collision is a shared first place, and not bad at all.)
    far = [(y, x, "north") for y in (0, 25, 100) for x in (0, 25, 50, 75, 100)][:14]
    state = make([], opponents=[(62, 64, "south"), *far])
    for seed in range(1, 6):
        r = search(state, 4000, seed=seed)
        assert r["move"] != FORWARD, r
        assert r["q"][FORWARD] < r["q"][r["move"]] - 0.2, r


RULE_W = [1.26790795, 0.05090288, 2.47439678, 6.62334069, 1.44994582,
          -3.65333150, -6.85286231, 5.20690717, -2.81591159]
DY, DX = (1, 0, -1, 0), (0, -1, 0, 1)


def reference_rule(state, player):
    """The fitted rule in plain Python: probabilities of forward, left, right."""
    board = np.ctypeslib.as_array(state.board) != 0
    alive = [i for i in range(20) if state.playern >> i & 1]

    def parts(i):
        w = state.players[i]
        return w & 127, w >> 8 & 127, w >> 16 & 3

    reach = set()
    for q in alive:
        if q != player:
            y, x, d = parts(q)
            for turn in (0, 3, 1):
                reach.add(((y + DY[(d + turn) % 4]) % 128, (x + DX[(d + turn) % 4]) % 128))
    y, x, d = parts(player)
    logit = [None] * 3
    for move, turn in enumerate((0, 3, 1)):
        f = (d + turn) % 4
        cy, cx = (y + DY[f]) % 128, (x + DX[f]) % 128
        if board[cy, cx]:
            continue
        blocked = sum(board[(cy + DY[k]) % 128, (cx + DX[k]) % 128] for k in range(4)) - 1
        diagonal = sum(board[(cy + u) % 128, (cx + v) % 128] for u in (-1, 1) for v in (-1, 1))
        seen, queue = {(cy, cx)}, [(cy, cx)]
        i = 0
        while i < len(queue) and len(queue) < 64:
            a, b = queue[i]
            i += 1
            for k in range(4):
                n = ((a + DY[k]) % 128, (b + DX[k]) % 128)
                if n not in seen and not board[n]:
                    seen.add(n)
                    queue.append(n)
        space = min(len(queue), 64)
        logit[move] = (RULE_W[0] * (move == 0) + RULE_W[1] * (move == 1) + RULE_W[2] * (blocked == 1)
                       + RULE_W[3] * (blocked == 2) + RULE_W[4] * (blocked == 3) + RULE_W[5] * diagonal / 4
                       + RULE_W[6] * ((cy, cx) in reach) + RULE_W[7] * space / 64 + RULE_W[8] * (space < 64))
    free = [v for v in logit if v is not None]
    if not free:
        return [0.0] * 3
    top = max(free)
    e = [0.0 if v is None else np.exp(v - top) for v in logit]
    return [v / sum(e) for v in e]


def test_rule_matches_python_reference():
    for seed, turns in ((3, 30), (4, 120), (5, 300), (6, 500), (7, 800)):
        state = midgame(seed, turns)
        for player in range(20):
            if not state.playern >> player & 1:
                continue
            out = F3()
            free = lib.mcts_rule_probs(ct.byref(state), player, out)
            want = reference_rule(state, player)
            assert free == sum(v > 0 for v in want), (seed, player)
            assert np.allclose(list(out), want, atol=1e-5), (seed, player, list(out), want)


def test_fitted_opponents_are_the_default_and_search_is_consistent():
    state = midgame(8, 150)
    tree = lib.mcts_create(100000, 2.0, 1, 16)  # no mcts_set_opponents call
    lib.mcts_reset(tree, ct.byref(state))
    assert lib.mcts_run(tree, 0, 1500) == 1500
    assert lib.mcts_inconsistent_stats(tree) == 0
    lib.mcts_destroy(tree)
    fitted, uniform = search(state, 1500, model=FITTED), search(state, 1500, model=UNIFORM)
    assert fitted["inconsistent"] == 0 and sum(fitted["n"]) == 1500
    assert fitted["q"] != uniform["q"]  # the two models really are different


def test_counts_and_availability():
    state = midgame(7, 60)
    r = search(state, 2000)
    assert r["sims"] == 2000 and sum(r["n"]) == 2000, r
    assert all(n <= m <= 2000 for n, m in zip(r["n"], r["m"]) if m), r
    assert 1 < r["nodes"] <= 2001, r


def test_trapped_samples_are_not_charged_to_forward():
    # Left is our only move. One cell further, a single exit remains, and an
    # opponent can take it first: in some samples that node has no free move.
    walls = [(63, 64), (64, 65), (65, 63), (63, 63), (65, 62), (63, 62)]
    state = make(walls, opponents=[(64, 60, "east")])
    r = search(state, 2000)
    assert r["move"] == LEFT and r["inconsistent"] == 0, r


def test_full_node_pool_keeps_searching():
    r = search(midgame(3, 30), 1000, nodes=10)
    assert r["nodes"] == 10 and sum(r["n"]) == 1000, r


def test_fixed_seed_is_reproducible_and_input_unchanged():
    state = midgame(5, 80)
    before = bytes(state)
    assert search(state, 800, seed=42) == search(state, 800, seed=42)
    assert bytes(state) == before


def test_death_value():
    v = lib.mcts_death_value
    assert abs(v(15, 0, 16) + 1) < 1e-6
    assert abs(v(0, 0, 16) - 1) < 1e-6
    assert abs(v(0, 1, 16) - (1 - 1 / 15)) < 1e-6  # two riders tie for first


def test_external_evaluator_interface():
    state = midgame(9, 50)
    tree = lib.mcts_create(100000, 2.0, 3, 16)
    lib.mcts_reset(tree, ct.byref(state))
    leaf = State()
    assert lib.mcts_select(tree, ct.byref(leaf)) == 1  # root first
    assert bytes(leaf) == bytes(state)
    assert lib.mcts_select(tree, ct.byref(leaf)) == -1  # backup is pending
    lib.mcts_backup(tree, None, 0.0)
    for _ in range(500):
        if lib.mcts_select(tree, ct.byref(leaf)) == 1:
            assert leaf.playern & 1  # we are alive in every leaf to evaluate
            lib.mcts_backup(tree, None, 0.25)
    n, m, q = I3(), I3(), F3()
    lib.mcts_root_stats(tree, n, m, q)
    assert sum(n) == 500 and all(-1 <= v <= 1 for v in q), (list(n), list(q))
    lib.mcts_destroy(tree)


def test_blocked_move_gets_its_child_later():
    # An opponent can take the cell two ahead of us, so at node (forward) the
    # next forward is only sometimes free. It must still be expanded.
    state = make([], opponents=[(62, 63, "east")])
    tree = lib.mcts_create(100000, 2.0, 1, 16)
    lib.mcts_reset(tree, ct.byref(state))
    leaf, seen = State(), set()
    for _ in range(3000):
        if lib.mcts_select(tree, ct.byref(leaf)) == 1:
            seen.add(_parts(leaf.players[0])[:2])
            lib.mcts_backup(tree, None, 0.0)
    assert (62, 64) in seen, sorted(seen)[:20]
    assert lib.mcts_inconsistent_stats(tree) == 0
    lib.mcts_destroy(tree)


def test_prior_steers_the_search():
    state = make([])
    tree = lib.mcts_create(1000, 5.0, 1, 16)
    lib.mcts_reset(tree, ct.byref(state))
    leaf, prior = State(), F3(0.01, 0.01, 0.98)
    for _ in range(301):
        if lib.mcts_select(tree, ct.byref(leaf)) == 1:
            lib.mcts_backup(tree, prior, 0.0)
    assert lib.mcts_best_move(tree) == RIGHT
    lib.mcts_destroy(tree)


def test_time_budget():
    state = midgame(11, 20)
    for budget in (50, 300):
        start = time.perf_counter()
        lib.choose_mcts_move(ct.byref(state), budget)
        elapsed = 1000 * (time.perf_counter() - start)
        assert budget * 0.9 <= elapsed <= budget + 60, (budget, elapsed)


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
