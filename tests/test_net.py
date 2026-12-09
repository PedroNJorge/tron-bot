"""The C network and search loop against PyTorch. Run after `make`:  python tests/test_net.py"""

import ctypes as ct
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tests")]

from export_net import export  # noqa: E402
from learning.features import State, encode, lib  # noqa: E402
from learning.model import TronNet, make_board  # noqa: E402
from test_theta0 import midgame  # noqa: E402

P = ct.POINTER
lib.net_load.argtypes = [ct.c_char_p]
lib.net_load.restype = ct.c_void_p
lib.net_free.argtypes = [ct.c_void_p]
lib.net_forward.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, P(ct.c_float)]
lib.mcts_create.argtypes = [ct.c_int, ct.c_float, ct.c_uint64, ct.c_int]
lib.mcts_create.restype = ct.c_void_p
lib.mcts_destroy.argtypes = [ct.c_void_p]
lib.mcts_reset.argtypes = [ct.c_void_p, P(State)]
lib.mcts_run_net.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
lib.mcts_run_net.restype = ct.c_int
lib.mcts_inconsistent_stats.argtypes = [ct.c_void_p]


def trained_or_random(seed=0):
    """A network with non-trivial weights: random init, plus noise so ReLUs are not all alike."""
    torch.manual_seed(seed)
    net = TronNet()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return net.eval()


def c_forward(handle, bits, heads, features):
    logits, value = (ct.c_float * 3)(), ct.c_float()
    lib.net_forward(handle, bits.ctypes.data, heads.ctypes.data, features.ctypes.data, logits, ct.byref(value))
    return np.array(list(logits)), value.value


def test_c_network_matches_pytorch():
    with tempfile.TemporaryDirectory() as folder:
        net = trained_or_random()
        torch.save(net.state_dict(), Path(folder) / "net.pt")
        path = export(Path(folder) / "net.pt")
        handle = lib.net_load(str(path).encode())
        assert handle
        worst = 0.0
        for seed, turns in ((1, 5), (2, 60), (3, 200), (4, 400), (5, 700), (6, 1000)):
            state = midgame(seed, turns)
            bits, heads, features = encode(state)
            with torch.no_grad():
                logits, value = net(make_board(torch.from_numpy(bits)[None], torch.from_numpy(heads)[None]),
                                    torch.from_numpy(features)[None])
            got, got_value = c_forward(handle, bits, heads, features)
            worst = max(worst, np.abs(got - logits[0].numpy()).max(), abs(got_value - float(value)))
        # random inputs too: many opponents, dense boards
        rng = np.random.default_rng(0)
        for _ in range(5):
            bits = np.packbits(rng.random(128 * 128) < 0.3).astype(np.uint8)
            heads = np.full(19, -1, np.int16)
            heads[:8] = rng.choice(128 * 128, 8, replace=False)
            features = rng.random(16).astype(np.float32)
            with torch.no_grad():
                logits, value = net(make_board(torch.from_numpy(bits)[None], torch.from_numpy(heads)[None]),
                                    torch.from_numpy(features)[None])
            got, got_value = c_forward(handle, bits, heads, features)
            worst = max(worst, np.abs(got - logits[0].numpy()).max(), abs(got_value - float(value)))
        lib.net_free(handle)
        assert worst < 2e-4, worst
        print("   largest difference to PyTorch: %.2e" % worst)


def test_bad_weight_file_is_refused():
    with tempfile.TemporaryDirectory() as folder:
        bad = Path(folder) / "bad.bin"
        bad.write_bytes(b"not a network")
        assert not lib.net_load(str(bad).encode())
        assert not lib.net_load(str(Path(folder) / "missing.bin").encode())


def test_search_loop_runs_and_is_consistent():
    with tempfile.TemporaryDirectory() as folder:
        torch.save(trained_or_random().state_dict(), Path(folder) / "net.pt")
        handle = lib.net_load(str(export(Path(folder) / "net.pt")).encode())
        state = midgame(9, 120)
        tree = lib.mcts_create(100000, 2.0, 1, 16)
        lib.mcts_reset(tree, ct.byref(state))
        assert lib.mcts_run_net(tree, handle, 0, 300) == 300
        assert lib.mcts_inconsistent_stats(tree) == 0
        start = time.perf_counter()
        done = lib.mcts_run_net(tree, handle, 200, 0)
        assert 0 < done and time.perf_counter() - start < 0.5
        print("   %d simulations in 200 ms" % done)
        lib.mcts_destroy(tree)
        lib.net_free(handle)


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
