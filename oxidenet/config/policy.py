"""Settings of `oxidenet train policy`: an MLP or a LoopNet on recorded games."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar

from pydantic import Field

from .base import RunConfig, Section, option
from .models import LoopNetConfig, MlpConfig


class Data(Section):
    path: Path = option(..., "games to train on (.oxg)", locked=True)
    endgames: Path | None = option(None, "endgame games (.oxg, tools/endgame-gen) mixed into every batch", locked=True)
    endgame_fraction: float = option(0.07, "share of each training batch taken from `endgames`", locked=True)
    min_elo: int = option(1800, "keep games where both players are rated at least this", locked=True)
    val_fraction: float = option(0.02, "share of the games held out for validation", locked=True)
    num_workers: int = option(0, "processes preparing batches in the background (0: in the main process)", ge=0)


class Training(Section):
    epochs: int = option(10, "total epochs, counting those already done when resuming", ge=0)
    batch_size: int = option(1024, "positions per batch", locked=True, gt=0)
    warmup_steps: int = option(500, "linear learning-rate warmup, then cosine decay to 0", locked=True, ge=0)
    lr: float | None = option(
        None,
        "peak learning rate (null: the network's, 5e-4 LoopNet, 1e-3 MLP); lower it to fine-tune",
        locked=True,
        gt=0,
    )
    grad_clip: float = option(1.0, "max gradient norm (0: off)", ge=0)
    value_weight: float = option(0.5, "weight of the value loss (the policy loss has weight 1)")
    moves_left_weight: float = option(0.1, "weight of the loss of `model.moves_left`", locked=True, ge=0)
    amp: bool = option(True, "mixed precision on CUDA (float16)")
    compile: bool = option(True, "torch.compile on CUDA: ~1.7x faster LoopNet after a few minutes of compiling")
    seed: int = option(0, "seed of the weights and the shuffling", locked=True)


class Validation(Section):
    every: int = option(0, "also validate every N steps (0: only at the end of each epoch)", ge=0)
    max_batches: int = option(0, "cap on the batches per validation (0: all)", ge=0)


class Logging(Section):
    every: int = option(100, "steps between training-metric logs", gt=0)
    save_every: int = option(5000, "also save last.pt every N steps (0: only at the end of each epoch)", ge=0)


class PolicyConfig(RunConfig):
    DEFAULT_MODEL: ClassVar[str] = "loopnet"

    data: Data
    model: Annotated[LoopNetConfig | MlpConfig, Field(discriminator="name")]
    training: Training = Training()
    validation: Validation = Validation()
    logging: Logging = Logging()
