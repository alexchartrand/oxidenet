"""Settings of `oxidenet train sandbox`: a tiny network learning endgames by self-play."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import model_validator

from .base import RunConfig, Section, option
from .models import ModelConfig
from .thinknet import Thinking


class Data(Section):
    tablebases: Path = option(Path("data/tablebases"), "directory of *.dtm files (tools/dtm-build)")
    endgames: list[str] = option(["KRvK", "KQvK", "KRRvK"], "endgames played")


class SelfPlay(Section):
    games: int = option(256, "games per generation, all played in parallel", gt=0)
    act: Literal["prior", "lookahead", "thinker"] = option(
        "lookahead", "what moves are sampled from (thinker: a ThinkNet's final policy)"
    )
    temperature: float = option(1.0, "sampling temperature (0: the best move)", ge=0)
    max_plies: int = option(100, "longer games are truncated", gt=0)
    start_dtm: int = option(3, "curriculum: plies from mate of generation 1's start positions (0: no limit)", ge=0)
    start_dtm_step: int = option(2, "curriculum: plies added to the limit per generation", ge=0)


class Targets(Section):
    gamma: float = option(0.97, "discount per ply")
    tau: float = option(0.02, "temperature of softmax(q / tau), the policy target and the lookahead actor", gt=0)
    value: Literal["td", "nstep", "max", "backup"] = option(
        "max", "value target (backup: the max over moves of the lines' backup, ThinkNet)"
    )
    lam: float = option(0.0, "TD(lambda): 0 = 1-step, 1 = game result")
    nstep: int = option(4, "steps of the nstep value target", gt=0)
    final_policy: Literal["1ply", "budget", "mix", "backup"] = option(
        "1ply", "ThinkNet, final policy: 1-ply target, thinker with a bigger budget, their average, or lines' backup"
    )
    prior_policy: Literal["final", "1ply"] = option("final", "ThinkNet, prior policy: the final policy or 1-ply target")
    branch_backup: Literal["min", "mean"] = option("min", "a move's branches: worst reply, or prior-weighted mean")
    budget_scale: int = option(2, "the bigger budget: K and D times this", gt=0)


class Training(Section):
    generations: int = option(20, "generations of self-play then training", ge=0)
    steps: int = option(200, "optimizer steps per generation", ge=0)
    batch_size: int = option(256, "positions per batch", gt=0)
    buffer_generations: int = option(4, "generations kept in the replay buffer", gt=0)
    lr: float = option(1e-3, "learning rate", gt=0)
    value_weight: float = option(1.0, "weight of the value loss")
    policy_loss: Literal["1ply", "pg"] = option("1ply", "cross-entropy to the 1-ply target, or actor-critic")
    entropy_weight: float = option(0.01, "pg: entropy bonus on the policy")
    is_clip: float = option(2.0, "pg: cap on the importance weight pi(move) / behavior prob")
    line_grad: bool = option(True, "ThinkNet: train the encoder through the line positions too")
    save_every: int = option(5, "keep gen-<n>.pt every N generations, and the last (0: only the last)", ge=0)
    seed: int = option(0, "seed of the weights and the games")


class Evaluation(Section):
    every: int = option(1, "generations between evaluations (0: never)", ge=0)
    value_positions: int = option(500, "value positions per endgame")
    mate_positions: int = option(50, "mate-test positions per endgame")
    max_plies: int = option(200, "longest mate-test game")


class SandboxConfig(RunConfig):
    DEFAULT_MODEL: ClassVar[str] = "loopnet"
    _SMALL: ClassVar[dict[str, Any]] = {"dim": 64, "heads": 4, "enc_layers": 2, "loop_layers": 1}
    MODEL_DEFAULTS: ClassVar[dict[str, dict[str, Any]]] = {
        "mlp": {"hidden": 256, "moves_left": False},
        "loopnet": {**_SMALL, "iterations": 1, "moves_left": False},
        "thinknet": _SMALL,
    }

    data: Data = Data()
    model: ModelConfig
    thinking: Thinking = Thinking()
    selfplay: SelfPlay = SelfPlay()
    targets: Targets = Targets()
    training: Training = Training()
    evaluation: Evaluation = Evaluation()

    @model_validator(mode="after")
    def _check_thinknet_options(self) -> SandboxConfig:
        if self.model.name != "thinknet":
            if self.selfplay.act == "thinker":
                raise ValueError("selfplay.act=thinker needs model.name=thinknet")
            backup = "backup" in (self.targets.value, self.targets.final_policy)
            if backup or self.thinking.branch != 1 or self.thinking.wide:
                raise ValueError("thinking.branch, thinking.wide and the backup targets need model.name=thinknet")
        return self
