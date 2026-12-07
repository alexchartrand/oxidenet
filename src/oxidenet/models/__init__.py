from collections.abc import Mapping
from typing import Any

import torch.nn as nn

from .loopnet import LoopNet
from .mlp import DRAW, LOSS, MLP, WIN, expected_score

__all__ = ["DRAW", "LOSS", "LoopNet", "MLP", "WIN", "build_model", "expected_score"]


def build_model(args: Mapping[str, Any]) -> nn.Module:
    """The network described by a run's settings (main.py's options, as saved in checkpoints).
    Runs saved before the `model` option existed are MLPs."""
    if args.get("model", "mlp") == "loopnet":
        return LoopNet(
            dim=args["dim"],
            heads=args["heads"],
            enc_layers=args["enc_layers"],
            loop_layers=args["loop_layers"],
            iterations=args["iterations"],
        )
    return MLP(hidden=args["hidden"], depth=args["depth"])
