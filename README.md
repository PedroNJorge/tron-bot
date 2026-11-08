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
territory agent for submission. `game.h` shares the existing C state layout.

## Compare

After `make`, using a Python environment with NumPy, Pygame and tqdm:

```bash
python viewer.py
python tournament.py
```

The viewer runs P1 through `play.py` against 16 opponents: eight space agents
and eight territory agents. Inputs use private `int64` boards and direction
names, matching the tournament interface. Every player has its own trail colour.

The tournament compares space versus territory. The original Python agents
remain available in `agents/`.
