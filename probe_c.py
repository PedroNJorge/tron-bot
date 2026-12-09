import os, random, sys
sys.path[:0] = ['.', 'tools']
os.environ.setdefault('TRON_MODEL', 'checkpoints/theta0/best_v1.pt')
from arena import grid_starts
from runner import new_state
import agents.mcts_cnet as m          # exports best_v1.pt to best_v1.bin the first time

random.seed(1)
s = new_state(grid_starts())
m.search(s, 200)                      # warm-up
for opponents in ('uniform', 'fitted'):
    m.lib.mcts_set_opponents(m._tree, 1 if opponents == 'fitted' else 0)
    for ms in (100, 500, 1000):
        m.search(s, ms)
        print(f'{opponents:8s} {ms:5d} ms -> {m.last["sims"]} simulations')
