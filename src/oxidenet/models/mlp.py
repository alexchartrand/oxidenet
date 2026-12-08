import torch
import torch.nn as nn
import torch.optim as optim

from oxidenet.game import POLICY_SIZE, NUM_PLANES

# Value head classes, from the side to move's point of view.
WIN, DRAW, LOSS = 0, 1, 2


class MLP(nn.Module):
    """Shared fully connected trunk with heads for policy logits over POLICY_SIZE moves, value logits
    over (win, draw, loss) for the side to move and, with `moves_left`, a moves-left estimate per move
    (see `moves_left_plies`)."""

    def __init__(self, hidden=1024, depth=2, value_hidden=128, moves_left=False):
        super(MLP, self).__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        in_f = NUM_PLANES * 8 * 8

        for _ in range(depth):
            layers += [nn.Linear(in_f, hidden), nn.ReLU()]
            in_f = hidden

        self.trunk = nn.Sequential(*layers)
        self.policy = nn.Linear(in_f, POLICY_SIZE)  # raw logits
        self.value = nn.Sequential(nn.Linear(in_f, value_hidden), nn.ReLU(), nn.Linear(value_hidden, 3))
        self.moves_left = nn.Linear(in_f, POLICY_SIZE) if moves_left else None

    def forward(
        self, x: torch.Tensor, legal: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """(policy logits (N, POLICY_SIZE), value logits (N, 3) for win / draw / loss, moves-left
        outputs (N, POLICY_SIZE) or None without the head). `legal` is accepted for a common
        interface with LoopNet and ignored: mask the logits yourself."""
        h = self.trunk(x)
        return self.policy(h), self.value(h), None if self.moves_left is None else self.moves_left(h)

    def getOptimizer(self, lr: float | None = None) -> optim.Optimizer:
        """AdamW at peak learning rate `lr` (default 1e-3)."""
        return optim.AdamW(self.parameters(), lr=1e-3 if lr is None else lr)


def moves_left_plies(moves_left: torch.Tensor) -> torch.Tensor:
    """Predicted plies to mate after each move (0 = the move mates) from the moves-left outputs, which
    are trained on log(1 + plies): precise near mate, coarse far from it. Only meaningful for legal
    moves in positions headed for mate."""
    return torch.expm1(moves_left.clamp(min=0))


def expected_score(value_logits: torch.Tensor) -> torch.Tensor:
    """P(win) - P(loss) for the side to move, in [-1, 1]."""
    wdl = torch.softmax(value_logits, dim=-1)
    return wdl[..., WIN] - wdl[..., LOSS]
