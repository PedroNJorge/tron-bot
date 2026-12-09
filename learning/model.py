"""The theta_0 network: full-torus branch, near branch and global features."""

import torch
from torch import nn

N_FEATURES = 16


def torus(cin, cout, stride):
    """3x3 convolution in which opposite edges are neighbours."""
    return nn.Conv2d(cin, cout, 3, stride, padding=1, padding_mode="circular")


class TronNet(nn.Module):
    def __init__(self, n_features=N_FEATURES):
        super().__init__()
        self.full = nn.Sequential(  # whole board
            torus(2, 8, 2), nn.ReLU(),    # 8 x 64 x 64
            torus(8, 16, 2), nn.ReLU(),   # 16 x 32 x 32
            torus(16, 32, 2), nn.ReLU(),  # 32 x 16 x 16
            torus(32, 32, 2), nn.ReLU(),  # 32 x 8 x 8
            torus(32, 32, 1), nn.ReLU(),
            torus(32, 32, 1), nn.ReLU(),
            nn.Conv2d(32, 8, 1), nn.ReLU(), nn.Flatten())  # 512
        self.near = nn.Sequential(  # full resolution around our head
            nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(),     # 16 x 15 x 15
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),  # 32 x 8 x 8
            nn.Conv2d(32, 8, 1), nn.ReLU(), nn.Flatten())  # 512
        self.trunk = nn.Sequential(nn.Linear(1024 + n_features, 64), nn.ReLU())
        self.policy = nn.Linear(64, 3)  # logits: forward, left, right
        self.value = nn.Linear(64, 1)

    def forward(self, board, features):
        """board: B x 2 x 128 x 128, our head at (64, 64) facing up."""
        near = board[:, :, 57:72, 57:72]
        h = torch.cat([self.full(board), self.near(near), features], dim=1)
        h = self.trunk(h)
        return self.policy(h), torch.tanh(self.value(h)).squeeze(1)


def make_board(bits, heads):
    """Turn encoder output (B x 2048 uint8, B x 19 int16) into the input tensor."""
    batch = bits.shape[0]
    shifts = torch.arange(7, -1, -1, device=bits.device, dtype=torch.uint8)
    occupied = ((bits.unsqueeze(-1) >> shifts) & 1).reshape(batch, 128 * 128).float()
    heads = heads.long()
    # Unused entries (-1) are sent to an extra cell that is cut off afterwards.
    index = torch.where(heads < 0, torch.full_like(heads, 128 * 128), heads)
    opponents = torch.zeros(batch, 128 * 128 + 1, device=bits.device)
    opponents.scatter_(1, index, 1.0)
    return torch.stack([occupied, opponents[:, :-1]], 1).reshape(batch, 2, 128, 128)


def mirror(board, features, policy):
    """Left-right reflection that keeps our head at column 64."""
    board = torch.roll(torch.flip(board, [3]), shifts=1, dims=3)
    features = torch.cat([features[:, 0:4], features[:, 8:12], features[:, 4:8],
                          features[:, 12:15], -features[:, 15:16]], 1)
    return board, features, policy[:, [0, 2, 1]]
