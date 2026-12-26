# Tron Bot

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
Chamber Edges Parity agent for submission. `engine/game.h` shares the existing
C state layout.

## Compare

After `make`, using a Python environment with NumPy, Pygame and tqdm:

```bash
python tools/viewer.py
python tools/tournament.py
```

Both tools run 17 riders on a wrapping board and call the agents directly,
not the submission's `play.py`. Starting positions and headings are random.
Every player has its own trail colour in the viewer.

The viewer runs five minimax agents (one opponent, depth 3), four
articulation agents, four Chamber Edges Parity agents and four local/global
CNN agents. The CNN agents need TensorFlow and
`models/cnn_local_global.keras`.

The tournament repeats four agents until the board has 17 riders: five space,
four territory, four territory-articulation and four chambers agents. It uses
`int64` boards and direction names.

## Full rooms and bottlenecks

`agents/chambers_full_rooms.py` keeps Chamber Edges Parity's safety and
branch selection, but credits the parity-adjusted capacity of every chamber
on the selected route instead of only crossing steps before a battlefront.

`agents.bottleneck.with_bottleneck(agent)` adds a six-move race to an existing
doorway. Flood fills verify the space denied to a rival. Arrival-time,
escape, remaining-space and territory checks can reject the override.
It replans each turn and leaves isolated filling to the base agent.

The original agents and `play.py` are unchanged. Compare all six agents with
and without the bottleneck rule against the same 16 local opponents:

```bash
make
python tools/evaluate_territory.py --output report/results/territory_variants.csv
```

For the minimax comparison, run:

```bash
python tools/evaluate_territory.py --minimax --games 32 --seed 42
```

This tests both chamber evaluations, without bottleneck interception, and saves
timing positions, individual move times and matched ranks under
`report/results/minimax*`. Two opponents at depth 3 are attempted only if depth 2
completes within the move limit. See `report/results/README.md` for the protocol.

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

## CNN

Generate teacher games with `python tools/gen_dataset.py`, then run
`tools/train_local_global.ipynb` to train the new two-channel CNN.

- `learning/networks/local_global.py`: local 16x16 features and global average
  pooling, with normal 3x3 convolutions, BatchNorm and ReLU.
- `learning/encoding.py`: occupied cells and all living heads. Opponent directions
  are ignored. Our heading centres and orients the input.
- `learning/networks/baseline.py`: original five-channel architecture.
- `learning/baseline_encoding.py`: original five-channel preprocessing.
- `learning/dataset.py`: teacher-game loader shared by both notebooks.
- `learning/layers.py`: shared circular padding.
- `agents/cnn.py`: loads `models/baseline.keras` once and plays with Keras.
- `agents/cnn_local_global.py`: loads `models/cnn_local_global.keras` once and
  plays with Keras. Both agents choose the legal action with the highest logit.

The new network accepts 32x32, 64x64 and 128x128 inputs with the same 552,260
trainable parameters. The notebook trains on the existing 128x128 games and saves
to `models/cnn_local_global.keras` and `models/cnn_local_global.npz`.

`tools/train_baseline.ipynb` preserves the original training workflow and outputs.
It exports to `models/baseline.keras` and `models/baseline.npz`. The existing
`agents/cnn.py` continues using this baseline, not the new network. The two
playable `.keras` models must be included in Git. Other Keras checkpoints are
ignored. TensorFlow is required to run the CNN agents and is provided by the
competition environment.

## AlphaZero game interface

After `make`, `learning/alphazero/game.py` provides `TronGame(size=32, seed=42)`
for 17-player games on 32x32, 64x64 or 128x128 boards. `getNextState(state, actions)`
takes player-indexed actions (forward=0, left=1, right=2), copies the state and
advances everyone simultaneously in C. Python samples starting positions, prepares
relative actions and move masks, and calls the existing C initialization and
simulation functions. `getCanonicalForm(state, player)` returns the two-channel
network input.
Dead players have no valid moves. Trapped living players get forward only so the
engine can resolve their death on the next simultaneous step.

`getRewards(state, next_state)` returns rank values for players who died in that
transition and for the final survivor. Simultaneous deaths share the average rank.
Values range from -1 for rank 17 to +1 for rank 1. `getGameEnded(state)` only
reports whether at most one player remains.

The C state layout remains unchanged. Sized games use an active region of the
128x128 buffer, with wrapping at the selected size. `move_xy_size()` and
`state_advance_size()` return 0 on success or -1 on invalid input. Existing
`move_xy()` and `state_advance()` retain their 128x128 behavior. Existing heuristic
agents, viewers and dataset generation remain 128x128. Search and self-play are
not implemented by this interface.

## AlphaZero neural network

`learning/alphazero/NeuralNet.py` provides `NeuralNet(game)`, initialized from the
existing `models/cnn_local_global.keras` without changing its architecture.
`predict(board)` takes a canonical input and returns action probabilities and a
scalar value. Search applies legal-action masks. `train(examples)` accepts
`(board, policy_probabilities, rank_value)` tuples of one board size at a time,
stacking only the current batch. `save_checkpoint(folder, filename)` and
`load_checkpoint(folder, filename)` use full `.keras` files, including Adam state.
`predict_batch(boards)` evaluates multiple same-sized canonical boards in one
Keras call and returns policies shaped `(N, 3)` and values shaped `(N,)`.
`predict(board)` uses the same path with a batch of one.

## AlphaZero search

`learning/alphazero/mcts.py` provides
`MCTS(game, nnet, num_simulations=100, cpuct=1.0, max_children=0)`. Each state has one `Node` with
policy priors, action visits, value sums and legal-action masks for each player.
PUCT selects actions independently, then `TronGame` applies them simultaneously.
New states are evaluated with one temporary CNN batch containing all living
players' perspectives. Encoded boards are not stored in nodes. Finalized rank
rewards are used for deaths and the last survivor. Values are not negated between
players.

`max_children` caps distinct joint actions per node, not visits or total tree
nodes. Zero keeps the original unlimited search. At the cap, a new proposal is
replaced by the stored joint action with the highest sum of per-player PUCT
scores. This is a fixed-width heuristic, not independent DUCT or progressive
widening. The training script exposes it as `--max-children`.

`getActionProb(state)` returns a policy per living player, proportional to root
action visits. With no action visits yet, it returns the masked CNN prior.
Search uses an explicit path rather than recursion. The tree is kept in memory
and can be reused while model weights are unchanged. Create a new `MCTS` after
training or loading different model weights.

## Self-play records

`learning/alphazero/coach.py` provides `Coach.executeEpisode()`, which returns
`(history, final_values)` without training. Each real turn stores one shared C
state and a dictionary of MCTS policies, where `policies[player]` is pi for that
player. The history and search statistics remain in RAM, not all canonical boards.

With complete rank values, `SelfPlayExamples(game, history, final_values)` gives
`NeuralNet.train()` indexed `(canonical_board, pi, rank_value)` examples. It keeps
references to the recorded states and encodes only the examples requested for
each training batch. If the turn limit is reached, survivors share the average of
the remaining ranks.

`Coach.learn(iterations, games_per_iteration, num_simulations=100,
checkpoint_folder='models', max_children=0)` repeats self-play and training,
saving `az_v<run>_<iteration>.keras` after each iteration. Each invocation chooses
the next run ID. Use `--load` to start a new run from an existing checkpoint.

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
