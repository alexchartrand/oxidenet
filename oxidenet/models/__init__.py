from collections.abc import Mapping
from typing import Any

from torch import nn

from .heads import DRAW, LOSS, WIN, expected_score, moves_left_plies, value_wdl
from .loopnet import LoopNet
from .mlp import MLP
from .thinknet import Lines, ThinkNet

__all__ = [
    "DRAW",
    "LOSS",
    "MLP",
    "WIN",
    "Lines",
    "LoopNet",
    "ThinkNet",
    "build_model",
    "expected_score",
    "moves_left_plies",
    "thinknet_from_loopnet",
    "value_wdl",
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


def thinknet_from_loopnet(
    loopnet_args: Mapping[str, Any],
    loopnet_state: Mapping[str, Any],
    *,
    reader_layers: int = 2,
    lines: int = 4,
    depth: int = 4,
    prior_iterations: int = 1,
) -> tuple[ThinkNet, dict[str, Any]]:
    """A ThinkNet whose prior is a trained LoopNet (its moves-left head dropped) and whose reader is new,
    with the settings to save in its checkpoints (`build_model` rebuilds it from them). The new reader
    starts as the identity on the prior's policy; its value head is untrained. `prior_iterations`: the
    looped-block iterations the LoopNet plays with (1, see uci.PLAY_ITERATIONS)."""
    args = {
        "model": "thinknet",
        "dim": loopnet_args["dim"],
        "heads": loopnet_args["heads"],
        "enc_layers": loopnet_args["enc_layers"],
        "loop_layers": loopnet_args["loop_layers"],
        "reader_layers": reader_layers,
        "lines": lines,
        "line_depth": depth,
        "prior_iterations": prior_iterations,
    }
    model = build_model(args)
    model.load_base(dict(loopnet_state))
    return model, args
