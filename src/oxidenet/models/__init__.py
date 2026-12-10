from collections.abc import Mapping
from typing import Any

import torch.nn as nn

from .loopnet import LoopNet
from .mlp import DRAW, LOSS, MLP, WIN, expected_score, moves_left_plies
from .thinknet import Lines, ThinkNet

__all__ = [
    "DRAW",
    "LOSS",
    "Lines",
    "LoopNet",
    "MLP",
    "ThinkNet",
    "WIN",
    "build_model",
    "expected_score",
    "moves_left_plies",
]


def build_model(args: Mapping[str, Any]) -> nn.Module:
    """The network described by a run's settings (main.py's options, as saved in checkpoints).
    Runs saved before the `model` option existed are MLPs. The moves-left head exists when the run
    trains it (`moves_left_weight` > 0; runs from before that option have none)."""
    moves_left = args.get("moves_left_weight", 0) > 0
    if args.get("model") == "thinknet":
        return ThinkNet(
            dim=args["dim"],
            heads=args["heads"],
            enc_layers=args["enc_layers"],
            reader_layers=args["reader_layers"],
            lines=args["lines"],
            depth=args["line_depth"],
            loop_layers=args.get("loop_layers", 0),
            prior_iterations=args.get("prior_iterations", 0),
        )
    if args.get("model", "mlp") == "loopnet":
        return LoopNet(
            dim=args["dim"],
            heads=args["heads"],
            enc_layers=args["enc_layers"],
            loop_layers=args["loop_layers"],
            iterations=args["iterations"],
            moves_left=moves_left,
        )
    return MLP(hidden=args["hidden"], depth=args["depth"], moves_left=moves_left)
