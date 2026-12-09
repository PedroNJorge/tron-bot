"""Train theta_0.

    python learning/train.py --data datasets/theta0/teacher --epochs 15
    python learning/train.py --data datasets/theta0/transcripts --init checkpoints/theta0/best.pt \
        --output checkpoints/theta0/finetuned --lr 3e-4 --epochs 5

Whole games are assigned to train or validation, never single positions.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from learning.model import TronNet, make_board, mirror  # noqa: E402

KEYS = ("bits", "heads", "features", "policy", "values")


def load(files):
    """Games saved with a teacher `moves` array or a search `policy` array (N x 3)."""
    parts = {k: [] for k in KEYS}
    for f in files:
        with np.load(f) as z:
            for k in KEYS:
                if k == "policy" and "policy" not in z.files:
                    parts[k].append(np.eye(3, dtype=np.float32)[z["moves"]])
                else:
                    parts[k].append(z[k])
    data = {k: torch.from_numpy(np.concatenate(v)) for k, v in parts.items()}
    data["moves"] = data["policy"].argmax(1)  # the most likely move, for the accuracy columns
    return data


def batch_of(data, index, device):
    b = {k: data[k][index].to(device, non_blocking=True) for k in KEYS}
    return make_board(b["bits"], b["heads"]), b["features"], b["policy"].float(), b["values"]


@torch.no_grad()
def validate(net, data, device, batch):
    net.eval()
    n = len(data["moves"])
    logits, values = [], []
    for i in range(0, n, batch):
        board, features, _, _ = batch_of(data, slice(i, i + batch), device)
        p, v = net(board, features)
        logits.append(p.cpu())
        values.append(v.cpu())
    logits, values = torch.cat(logits), torch.cat(values)
    moves = data["moves"].long()
    free = data["features"][:, [0, 4, 8]] > 0.5
    guess = logits.masked_fill(~free, -1e9).argmax(1)
    choice = free.sum(1) >= 2  # positions where there is something to decide
    turning = choice & (moves != 0)
    correct = guess == moves
    return dict(
        policy_loss=-(data["policy"] * F.log_softmax(logits, 1)).sum(1).mean().item(),
        accuracy=correct[choice].float().mean().item(),
        turn_accuracy=correct[turning].float().mean().item() if turning.any() else float("nan"),
        value_mse=F.mse_loss(values, data["values"]).item())


def alive_baseline(train, valid):
    """Value error when predicting from the number of living opponents only."""
    key = lambda d: (d["features"][:, 12] * 15).round().long()
    total = torch.zeros(16).index_add_(0, key(train), train["values"])
    count = torch.zeros(16).index_add_(0, key(train), torch.ones(len(train["values"])))
    table = torch.where(count > 0, total / count.clamp(min=1), train["values"].mean())
    return F.mse_loss(table[key(valid)], valid["values"]).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True, help="folders of .npz games")
    parser.add_argument("--output", default=str(ROOT / "checkpoints" / "theta0"))
    parser.add_argument("--init", help="checkpoint to start from")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    files = sorted(f for d in args.data for f in Path(d).glob("*.npz") if ".tmp" not in f.name)
    if len(files) < 2:
        raise SystemExit("Need at least two games")
    order = np.random.default_rng(args.seed).permutation(len(files))
    n_valid = max(1, len(files) // 10)
    valid = load([files[i] for i in order[:n_valid]])
    train = load([files[i] for i in order[n_valid:]])
    n = len(train["moves"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{len(files)} games: {n} training and {len(valid['moves'])} validation samples on {device}")
    baseline = alive_baseline(train, valid)
    print(f"value baseline (opponents alive only): mse {baseline:.4f}")

    net = TronNet().to(device)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=device, weights_only=True))
    optimiser = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = max(1, n // args.batch) * args.epochs
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps, eta_min=args.lr / 20)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")

    for epoch in range(1, args.epochs + 1):
        net.train()
        start, total, count = time.time(), 0.0, 0
        permutation = torch.randperm(n)
        for i in range(max(1, n // args.batch)):
            board, features, policy, value = batch_of(train, permutation[i * args.batch:(i + 1) * args.batch], device)
            if torch.rand(()) < 0.5:
                board, features, policy = mirror(board, features, policy)
            logits, predicted = net(board, features)
            policy_loss = -(policy * F.log_softmax(logits, 1)).sum(1).mean()
            loss = policy_loss + args.value_weight * F.mse_loss(predicted, value)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimiser.step()
            schedule.step()
            total += loss.item()
            count += 1
        m = validate(net, valid, device, args.batch)
        score = m["policy_loss"] + args.value_weight * m["value_mse"]
        torch.save(net.state_dict(), out / "last.pt")
        mark = ""
        if score < best:
            best, mark = score, "  <- best"
            torch.save(net.state_dict(), out / "best.pt")
        print(f"epoch {epoch:2d}  train {total / count:.4f}  valid policy {m['policy_loss']:.4f}  "
              f"acc {m['accuracy']:.3f}  turn acc {m['turn_accuracy']:.3f}  "
              f"value mse {m['value_mse']:.4f} (baseline {baseline:.4f})  "
              f"{time.time() - start:.0f}s{mark}", flush=True)


if __name__ == "__main__":
    main()
