"""What the networks' value and moves-left outputs mean."""

import torch

# Value head classes, from the side to move's point of view.
WIN, DRAW, LOSS = 0, 1, 2


def expected_score(value_logits: torch.Tensor) -> torch.Tensor:
    """P(win) - P(loss) for the side to move, in [-1, 1]."""
    wdl = torch.softmax(value_logits, dim=-1)
    return wdl[..., WIN] - wdl[..., LOSS]


def value_wdl(t: torch.Tensor) -> torch.Tensor:
    """(N, 3) soft WDL of scalar value targets t: win max(t, 0), loss max(-t, 0), draw 1 - |t|."""
    wdl = torch.zeros(len(t), 3, device=t.device)
    wdl[:, WIN], wdl[:, LOSS], wdl[:, DRAW] = t.clamp(min=0), (-t).clamp(min=0), 1 - t.abs()
    return wdl


def moves_left_plies(moves_left: torch.Tensor) -> torch.Tensor:
    """Predicted plies to mate after each move (0 = the move mates) from the moves-left outputs, which
    are trained on log(1 + plies): precise near mate, coarse far from it. Only meaningful for legal
    moves in positions headed for mate."""
    return torch.expm1(moves_left.clamp(min=0))
