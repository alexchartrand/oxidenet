import torch
import torch.nn as nn
import torch.optim as optim

from oxidenet.game import POLICY_SIZE, NUM_PLANES

# Value head classes, from the side to move's point of view.
WIN, DRAW, LOSS = 0, 1, 2


class MLP(nn.Module):
    """Shared fully connected trunk with two heads: policy logits over POLICY_SIZE moves and
    value logits over (win, draw, loss) for the side to move."""

    def __init__(self, hidden=1024, depth=2, value_hidden=128):
        super(MLP, self).__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        in_f = NUM_PLANES * 8 * 8

        for _ in range(depth):
            layers += [nn.Linear(in_f, hidden), nn.ReLU()]
            in_f = hidden

        self.trunk = nn.Sequential(*layers)
        self.policy = nn.Linear(in_f, POLICY_SIZE)  # raw logits
        self.value = nn.Sequential(nn.Linear(in_f, value_hidden), nn.ReLU(), nn.Linear(value_hidden, 3))

    def forward(self, x: torch.Tensor, legal: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(policy logits (N, POLICY_SIZE), value logits (N, 3) for win / draw / loss).
        `legal` is accepted for a common interface with LoopNet and ignored: mask the logits yourself."""
        h = self.trunk(x)
        return self.policy(h), self.value(h)

    def getOptimizer(self):
        return optim.AdamW(self.parameters(), lr=1e-3)


def expected_score(value_logits: torch.Tensor) -> torch.Tensor:
    """P(win) - P(loss) for the side to move, in [-1, 1]."""
    wdl = torch.softmax(value_logits, dim=-1)
    return wdl[..., WIN] - wdl[..., LOSS]
