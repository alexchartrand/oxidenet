"""The networks' settings. `model.name` chooses the class, so each network only accepts its own options."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import Field, TypeAdapter

from .base import Section, option


class MlpConfig(Section):
    """The fully connected baseline."""

    name: Literal["mlp"] = option("mlp", "network: loopnet, mlp or thinknet", size=True)
    hidden: int = option(1024, "width of the hidden layers", size=True, gt=0)
    depth: int = option(2, "number of hidden layers", size=True, gt=0)
    value_hidden: int = option(128, "width of the value head's hidden layer", size=True, gt=0)
    moves_left: bool = option(True, "moves-left head: plies to mate after each move", locked=True)


class LoopNetConfig(Section):
    """The search-free transformer with looped move refinement (docs/brain.md, "Phase 2")."""

    name: Literal["loopnet"] = option("loopnet", "network: loopnet, mlp or thinknet", size=True)
    dim: int = option(256, "token width", size=True, gt=0)
    heads: int = option(8, "attention heads", size=True, gt=0)
    enc_layers: int = option(6, "square transformer layers", size=True, ge=0)
    loop_layers: int = option(2, "layers in the looped block", size=True, ge=0)
    # Not a size: the looped block's weights are shared, so this can change between sessions.
    iterations: int = option(4, "maximum iterations of the looped block; each training batch draws 1..N", ge=0)
    moves_left: bool = option(
        True, "moves-left head: plies to mate after each move, used to pick the fastest mate", locked=True
    )


class ThinkNetConfig(Section):
    """A LoopNet prior and a reader of the lines played on the board (docs/brain.md, "ThinkNet")."""

    name: Literal["thinknet"] = option("thinknet", "network: loopnet, mlp or thinknet", size=True)
    dim: int = option(256, "token width (of the LoopNet in a warm start)", size=True, gt=0)
    heads: int = option(8, "attention heads", size=True, gt=0)
    enc_layers: int = option(6, "prior: square transformer layers", size=True, ge=0)
    loop_layers: int = option(
        0, "prior: layers in the looped block (a warm start can drop the LoopNet's: 0)", size=True, ge=0
    )
    prior_iterations: int = option(
        0, "prior: iterations of the looped block (a warm start: the ones the LoopNet plays with)", size=True, ge=0
    )
    reader_layers: int = option(2, "reader transformer layers", size=True, ge=0)
    # Not a size, but marked as one: a run started from a ThinkNet must keep it.
    reader_input: Literal["refined", "encoder"] = option(
        "refined", "the reader's root tokens: after the prior's looped block, or straight from the encoder", size=True
    )
    lines: int = option(4, "root lines K", ge=0)
    line_depth: int = option(4, "plies per line D", ge=0)


ModelConfig = Annotated[LoopNetConfig | MlpConfig | ThinkNetConfig, Field(discriminator="name")]
"""Any network's settings."""


def parse_model_config(values: Mapping[str, Any]) -> LoopNetConfig | MlpConfig | ThinkNetConfig:
    return TypeAdapter(ModelConfig).validate_python(dict(values))
