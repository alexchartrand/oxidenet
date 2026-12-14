"""What the trainers share: the run directory, and for the two trainers that work in generations (`training.thinknet`
and `sandbox.train`) the checkpoints, the optimizer step and the network's reading of a batch."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from oxidenet.config import RunConfig, to_yaml
from oxidenet.models import Lines, ThinkNet
from oxidenet.thinking.expand import dense_legal, per_slot


def save_config(out: Path, config: RunConfig, command: str) -> None:
    """Creates the run directory `out` with its config.yaml: `command --config <it>` starts the same run again."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(f"# {command} --config {out / 'config.yaml'}\n{to_yaml(config)}")


def log_metrics(out: Path, row: dict[str, Any]) -> None:
    """Appends `row` to metrics.jsonl, NaN as null."""
    row = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}
    with open(out / "metrics.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def save_generation(
    out: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: RunConfig,
    generation: int,
    *,
    every: int,
    last: bool,
) -> None:
    """Overwrites last.pt, the only file with the optimizer's state (two thirds of its size), and every `every`
    generations (0: never) and for the `last` one also keeps the weights in gen-<generation>.pt."""
    weights = {"model": model.state_dict(), "config": config.model_dump(mode="json"), "generation": generation}
    # Written beside, then renamed: an interruption while saving leaves the previous last.pt whole.
    partial = out / "last.pt.tmp"
    torch.save({**weights, "optimizer": optimizer.state_dict()}, partial)
    partial.replace(out / "last.pt")
    if last or (every and generation % every == 0):
        torch.save(weights, out / f"gen-{generation:03d}.pt")


def optimizer_step(model: torch.nn.Module, optimizer: torch.optim.Optimizer, loss: torch.Tensor) -> None:
    """One step on `loss`, the gradient's norm clipped to 1."""
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


@dataclass
class BatchRead:
    """A ThinkNet's reading of a batch: log-probabilities per legal move (N, MAX_MOVES), 0 on the padding, and WDL
    logits (N, 3), before (prior) and after (final) reading the lines."""

    legal: torch.Tensor
    """Which of the MAX_MOVES entries are moves (the others are padding)."""
    logp_prior: torch.Tensor
    prior_value: torch.Tensor
    logp_final: torch.Tensor
    final_value: torch.Tensor
    q: torch.Tensor
    """The reader's estimate of each move's backed-up value (N, MAX_MOVES), 0 on the padding."""


def read_batch(
    model: ThinkNet, batch: dict[str, torch.Tensor], device: torch.device | str, *, branch: int, line_grad: bool
) -> BatchRead:
    """Reads the positions of a `thinking.samples` batch with the lines stored in it."""
    slots = batch["slots"].to(device)
    wide = batch["child_value"].shape[1] > 0
    lines = Lines(
        batch["line_planes"],
        batch["line_move"],
        batch["line_valid"],
        batch["line_result"],
        batch["line_value"],
        branch,
        batch["slots"] if wide else None,
        batch["child_value"] if wide else None,
        batch["child_result"] if wide else None,
    ).to(device)
    prior, prior_value, final, final_value, q = model.read(
        batch["planes"].to(device).float(), dense_legal(slots), lines, line_grad=line_grad
    )
    legal = slots >= 0
    logp_prior, logp_final = (
        torch.where(legal, torch.log_softmax(per_slot(logits, slots).float(), -1), 0.0) for logits in (prior, final)
    )
    move_q = torch.where(legal, q.gather(1, slots.clamp(min=0)), 0.0)
    return BatchRead(legal, logp_prior, prior_value, logp_final, final_value, move_q)
