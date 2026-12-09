# Evaluation results

Run from the repository root after `make`, using Python 3.13 with NumPy and TensorFlow.

## Territory agents

```sh
python tools/evaluate_territory.py
```

Each of 32 layouts is played twelve times, once per tested variant. All variants
use the same starts, focal seat, and 16 opponents: eight Chamber Edges Parity
and eight Articulation bots. The six base agents are Space, Voronoi Territory,
Articulation, Chambers, Chamber Edges Parity and Full Rooms. Each is also
tested with the bottleneck rule. The focal seat changes between layouts.

`territory_variants.csv` records the tested rider's rank in each game.
`territory_variants_starts.csv` records every rider's initial position and heading.
`territory_variants_summary.csv` contains mean ranks, first-place counts and move times.

These are local-agent comparisons, not predictions of competition rank.

## Minimax

```sh
python tools/evaluate_territory.py --minimax --games 32 --seed 42
```

Both chamber evaluations are tested without search, with one opponent at
depth 3, two at depth 2, and three at depths 1 and 2. Two opponents at depth 3
are tested only if depth 2 passes the timing screen and all 32 games.
The predicted moves of unsearched riders always use original Chamber Edges Parity.

The timing screen uses saved opening, first close-contact and first isolated
positions from eight local games. Configurations exceeding 1.5 seconds are
excluded from the rank comparison. A game stops if the tested rider exceeds
the limit, and that configuration is excluded from further batches.

- `minimax_positions.npz` saves boards, packed heads, living masks, seeds, seats,
  turns and position types used for the timing screen.
- `minimax_starts.csv` saves every rider's start for all 32 layouts.
- `minimax_moves.csv` saves individual wall-clock decision times in milliseconds,
  including Python conversion, for both the screen and game decisions.
- `minimax.csv` saves completed or stopped game results.
- `minimax_summary.csv` saves ranks, wins, average and maximum decision times.
  Blank ranks mean the configuration did not complete all games within the limit.

Games use the same local opponents and seats as the territory comparison.
Move times combine the screen and game decisions when both are available.
There is no internal search deadline. The evaluator checks elapsed time after
the call returns and rejects over-budget configurations.

## AlphaZero checkpoints

```sh
python tools/evaluate_alphazero.py models/az_v001_010.keras models/cnn_local_global.keras
python tools/evaluate_alphazero.py models/az_v002_001.keras models/cnn_local_global.keras
python tools/evaluate_alphazero.py models/az_v003_010.keras models/cnn_local_global.keras
python tools/evaluate_alphazero.py models/az_v004_001.keras models/cnn_local_global.keras
```

Each comparison uses seeds 42–45. Every game contains four riders of each
type plus one extra. The extra rider belongs to a different type in each
game, giving 17 ranks per type across four games. The types are the
checkpoint CNN, supervised CNN, Chamber Edges Parity, and Articulation.
Both CNNs play without search.

Each checkpoint produces `<checkpoint>.csv` with all rider ranks,
`<checkpoint>_starts.csv` with the starts, and `<checkpoint>_summary.csv`
with mean ranks. The evaluation requires the corresponding local checkpoints.

| Checkpoint | Training board | Batches × games | Simulations per move | Joint-action cap |
|---|---|---|---|---|
| az_v001_010 | 32×32 | 10×4 | 100 | None |
| az_v002_001 | 128×128 | 1×5 | 100 | None |
| az_v003_010 | 32×32 | 10×4 | 200 | 20 |
| az_v004_001 | 128×128 | 1×1 | 500 | 20 |

All four runs started from `models/cnn_local_global.keras`.

## Rules

All games use the simultaneous C simulator on a wrapping 128×128 board,
with a 2,000-turn cap. Later elimination ranks higher. Riders eliminated
together share the average of their places, as do survivors at the turn cap.
Starts are sampled without replacement from the board using Python's
`random.Random(seed)`. Heading codes are south=0, west=1, north=2, east=3.
Opponents choose new moves every turn, rather than replaying fixed moves.
Ranks come from completed games. Move times exclude model loading.
Territory layouts run in four worker processes, so their wall-clock move
times include concurrent execution. The scripts record move times but do not
apply a move deadline.
