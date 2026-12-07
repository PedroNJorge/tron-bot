#!/bin/bash
# Runs in order of importance; each result is kept as soon as it finishes.
mkdir -p results
A="uv run python tools/arena.py --baseline chambers_edges_parity --first-seed 200000 --workers 4"

# 1. new network alone (about 40 min)
TRON_MODEL=checkpoints/theta0/best_v1.pt $A --candidate theta0 --seeds 80 --output results/v1.jsonl

# 2. search with 200 simulations on the new network (about 1 h)
MCTS_SIMS=200 TRON_MODEL=checkpoints/theta0/best_v1.pt $A --candidate mcts_net --seeds 80 --output results/mcts200_v1.jsonl

# 3. old network alone, to compare with 1 (about 40 min)
TRON_MODEL=checkpoints/theta0/best_v0.pt $A --candidate theta0 --seeds 80 --output results/v0.jsonl

# 4. search with 1000 simulations, fewer seeds (about 2 h)
MCTS_SIMS=1000 TRON_MODEL=checkpoints/theta0/best_v1.pt $A --candidate mcts_net --seeds 30 --output results/mcts1000_v1.jsonl
