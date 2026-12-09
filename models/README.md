# Models

Checkpoints are named `az_v<run>_<iteration>.keras`.
`run` grows by one for each training run and `iteration` restarts at 1.
Evaluation always uses 128×128 boards, whatever size was used for training.

Starting points:

- `cnn_local_global.keras`: supervised local/global CNN used to start AlphaZero.
- `baseline.keras`: older supervised CNN.

## Lineage

| Run | Started from | Training board | Training settings |
| --- | --- | --- | --- |
| v001 | `cnn_local_global.keras` | 32 | 10 iterations, 4 games/iteration, 100 simulations |
| v002 | `cnn_local_global.keras` | 128 | 1 iteration, 5 games, 100 simulations |
| v003 | `cnn_local_global.keras` | 32 | 10 iterations, 4 games/iteration, 200 simulations, maximum 20 children/node, CPU |
