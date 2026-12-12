"""Trainers: `policy` on recorded games (MLP, LoopNet) and `thinknet` on lines played by the network."""

from .metrics import History, Meter
from .plot import plot_curves
from .policy import (
    Losses,
    TrainConfig,
    Trainer,
    compute_losses,
    evaluate,
    warmup_cosine,
)

__all__ = [
    "History",
    "Losses",
    "Meter",
    "TrainConfig",
    "Trainer",
    "compute_losses",
    "evaluate",
    "plot_curves",
    "warmup_cosine",
]
