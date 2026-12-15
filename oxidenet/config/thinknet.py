"""Settings of `oxidenet train thinknet`: a ThinkNet on full chess, from a trained LoopNet."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Literal

from .base import RunConfig, Section, option
from .models import ThinkNetConfig


class Data(Section):
    path: Path = option(..., "games the root positions come from (.oxg)")
    min_elo: int = option(2100, "keep games where both players are rated at least this")
    val_fraction: float = option(0.02, "share of the games held out for validation")
    min_ply: int = option(8, "roots at least this many plies into their game")
    puzzles: Path | None = option(None, "Lichess-format puzzle CSV for puzzle roots")
    puzzle_fraction: float = option(0.0, "share of each generation's roots taken from `puzzles`", ge=0, le=1)
    puzzle_limit: int = option(200_000, "puzzles read from `puzzles`, its first ones (0: all)", ge=0)


class Thinking(Section):
    branch: int = option(1, "opponent replies B at ply 2 (K x B lines)", gt=0)
    wide: bool = option(False, "the reader also sees every legal move's child")
    repetition: int = option(2, "a line repeating a position this often is a draw", gt=0)


class Targets(Section):
    gamma: float = option(1.0, "discount per ply in the backup (1: none)")
    tau: float = option(0.05, "temperature of the policy target softmax(q_backup / tau)", gt=0)
    keep_prior: bool = option(False, "policy target prior * exp(q_backup / tau) instead")
    value: Literal["max", "mean"] = option("max", "z: the max of q_backup, or its mean under the policy target")
    branch_backup: Literal["min", "mean"] = option("min", "a move's branches: worst reply, or prior-weighted mean")
    final_policy: Literal["backup", "1ply"] = option("backup", "target of the final policy")


class Training(Section):
    generations: int = option(20, "generations of thinking then training", ge=0)
    roots: int = option(4096, "root positions per generation", gt=0)
    steps: int = option(200, "optimizer steps per generation", ge=0)
    batch_size: int = option(128, "positions per batch", gt=0)
    buffer_generations: int = option(4, "generations kept in the replay buffer", gt=0)
    freeze_prior: int = option(0, "first generations that train the reader only", ge=0)
    lr: float = option(1e-4, "learning rate", gt=0)
    value_weight: float = option(1.0, "weight of the value losses")
    human_weight: float = option(0.1, "anchor: prior on the human move")
    result_weight: float = option(0.1, "anchor: prior value on the game result")
    puzzle_weight: float = option(0.0, "final policy on the puzzle solution move")
    q_weight: float = option(0.0, "auxiliary: the reader predicts each move's q_backup", ge=0)
    anchor_batch: int = option(0, "fresh game positions per step for the anchors (0: the batch's roots)", ge=0)
    puzzle_value: bool = option(True, "puzzle roots train the values too, not only the policies")
    line_grad: bool = option(False, "train the encoder through the line positions too (memory heavy)")
    amp: bool = option(False, "mixed precision on CUDA (bfloat16), in training and thinking")
    compile: bool = option(True, "torch.compile the transformer layers on CUDA")
    save_every: int = option(5, "keep gen-<n>.pt every N generations, and the last (0: only the last)", ge=0)
    seed: int = option(0, "seed of the reader's weights and the sampling")


class Evaluation(Section):
    every: int = option(1, "generations between evaluations (0: never)", ge=0)
    roots: int = option(1024, "held-out game positions")
    puzzles: Path | None = option(None, "puzzle CSV for the puzzle accuracy at each evaluation")
    puzzle_limit: int = option(1000, "puzzles read from `puzzles`", gt=0)


class ThinkNetTrainConfig(RunConfig):
    DEFAULT_MODEL: ClassVar[str] = "thinknet"
    MODEL_DEFAULTS: ClassVar[dict[str, dict[str, Any]]] = {"thinknet": {"prior_iterations": 1}}

    data: Data
    model: ThinkNetConfig
    thinking: Thinking = Thinking()
    targets: Targets = Targets()
    training: Training = Training()
    evaluation: Evaluation = Evaluation()
