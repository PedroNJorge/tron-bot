# por-definir-ia

## Build

```bash
make
```

This compiles the simulator, algorithms, evaluations and C agents into `libtron.so`.
Python loads this library using `ctypes`.

## C agents

- `agents/space.c`: choose the move with the most reachable free cells.
- `agents/territory.c`: choose the move with the most uncontested Voronoi territory.

Both try forward, left and right and reject occupied destinations. They use the
simulator's movement function to check whether an opponent could enter the same
cell next turn. Moves without that risk take priority, then space or territory
decides. If every move is risky, the agent still chooses the highest-scoring one.
Equal scores and risks keep the first move.

Each candidate moves only our own head. Neither agent predicts opponents' actual
choices or future trails. Voronoi scores are static estimates, not guaranteed
ownership. The collision check covers possible head-on collisions next turn only.

The matching `.py` files only convert inputs and call C. `play.py` selects the
territory agent for submission. `engine/game.h` shares the existing C state layout.

## Compare

After `make`, using a Python environment with NumPy, Pygame and tqdm:

```bash
python tools/viewer.py
python tools/tournament.py
```

The viewer and tournament both run 17 players together, repeating space,
territory and territory-articulation agents until the board has 17 riders:
six space, six territory and five territory-articulation agents.
Starting positions and headings are random. Inputs use private `int64` boards
and direction names. Every player has its own trail colour in the viewer.
These tools call the agents directly, not the submission's `play.py`.
The original Python agents remain available in `agents/`.

## Articulation variant

`agents/territory_articulation.c` copies the territory agent's move selection,
but uses `evaluate_articulated_territory()` to score each candidate. The original
agent and `play.py` are unchanged.

The evaluation restricts analysis to our Voronoi territory and the candidate
head. If removing that head separates the territory, it counts only the largest
remaining branch. Otherwise, it returns the normal territory count. Tied and
opponent-owned cells are excluded only from this estimate, not from the real
board. This handles the doorway at our head, not every future doorway or the
problem of finding a route through every cell. It does not ban articulation
points or change collision-risk priority.

Build, then run the viewer or tournament:

```bash
make
python tools/viewer.py
python tools/tournament.py
```

Tournament statistics use the existing per-player win-count format and fixed
agent slots, not a paired rank benchmark or results grouped by agent type.

## Open-loop MCTS (step 1, smoke test)

- `agents/mcts.c`: search over our own move sequences. Opponents are re-sampled
  on every simulation, uniformly over their free moves.
- Leaf values are **random in [-1, 1]**, standing in for the network. Deaths and
  wins use real values. This checks the search; it is not a strong player.
- `mcts_select` / `mcts_backup` let the network supply the prior and value.
- `agents/mcts.py`: Python wrapper. `MCTS_TIME_MS` sets the search time.

```bash
make
python tests/test_mcts.py
```

`play.py` is unchanged.

## theta_0 network

The first network for the search, trained to imitate `chambers_edges_parity`.
Needs NumPy and PyTorch.

```bash
make
python tests/test_theta0.py
python tools/gen_theta0.py --games 400
python learning/train.py --data datasets/theta0/teacher --epochs 15
python tools/arena.py --candidate theta0 --baseline chambers_edges_parity --seeds 40
```

| File | Content |
|---|---|
| `engine/encoder.c` | board input (2 x 128 x 128 torus) and the 16 global features |
| `learning/features.py` | Python access to the encoder |
| `learning/model.py` | network, input unpacking, mirroring |
| `learning/train.py` | training; saves `checkpoints/theta0/best.pt` |
| `tools/gen_theta0.py` | teacher games with 16 riders on shifted-grid starts |
| `tools/gen_from_transcripts.py` | fine-tuning samples from chosen teams in transcripts |
| `tools/train_theta0.ipynb` | the same steps on Kaggle |
| `agents/theta0.py` | plays the network without search (`TRON_MODEL` picks a checkpoint) |

`acc` and `turn acc` in the training log are agreement with the teacher where
two or more moves are free; `turn acc` only where the teacher turned. Playing
strength is decided by the arena, not by these.
