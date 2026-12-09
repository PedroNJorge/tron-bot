# save as probe.py in the repository root and run: uv run python probe.py
import os, sys, random
sys.path[:0] = ['.', 'tools']
os.environ['TRON_MODEL'] = 'checkpoints/theta0/best_v1.pt'
from arena import grid_starts
from runner import new_state
import agents.mcts_net as m
random.seed(1); s = new_state(grid_starts())
m.search(s, 200)                      # warm-up, loads the model
for ms in (100, 500, 1000):
    m.search(s, ms); print(ms, 'ms ->', m.last['sims'], 'simulations')
