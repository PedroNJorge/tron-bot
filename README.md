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

## CNN baseline

Generate teacher games with `python tools/gen_dataset.py`, then run
`tools/train_cnn.ipynb` to train, evaluate and export the CNN.

- `learning/network.py`: Keras model and circular padding.
- `learning/encoding.py`: board preprocessing shared by training and playing.
- `learning/inference.py`: NumPy inference, without TensorFlow.
- `agents/cnn.py`: loads `models/baseline.npz` once and chooses legal moves.

The notebook saves playable weights to `models/baseline.npz` and the full Keras
model to `models/baseline.keras`. Keras models are kept locally and ignored by Git.
