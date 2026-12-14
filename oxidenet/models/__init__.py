from collections.abc import Mapping
from typing import Any

from oxidenet.config.models import LoopNetConfig, MlpConfig, ThinkNetConfig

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


def build_model(config: MlpConfig | LoopNetConfig | ThinkNetConfig) -> MLP | LoopNet | ThinkNet:
    """A network with fresh weights from its settings."""
    if isinstance(config, ThinkNetConfig):
        return ThinkNet(
            dim=config.dim,
            heads=config.heads,
            enc_layers=config.enc_layers,
            reader_layers=config.reader_layers,
            lines=config.lines,
            depth=config.line_depth,
            loop_layers=config.loop_layers,
            prior_iterations=config.prior_iterations,
            reader_input=config.reader_input,
        )
    if isinstance(config, LoopNetConfig):
        return LoopNet(
            dim=config.dim,
            heads=config.heads,
            enc_layers=config.enc_layers,
            loop_layers=config.loop_layers,
            iterations=config.iterations,
            moves_left=config.moves_left,
        )
    return MLP(hidden=config.hidden, depth=config.depth, value_hidden=config.value_hidden, moves_left=config.moves_left)


def thinknet_from_loopnet(config: ThinkNetConfig, loopnet_state: Mapping[str, Any]) -> ThinkNet:
    """A ThinkNet whose prior is a trained LoopNet of the same sizes (its moves-left head dropped) and whose
    reader is new: it starts as the identity on the prior's policy; its value head is untrained."""
    model = build_model(config)
    model.load_base(dict(loopnet_state))
    return model
