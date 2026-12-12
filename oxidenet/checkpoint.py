"""Saving and restoring networks and training state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from oxidenet.config import legacy
from oxidenet.config.models import LoopNetConfig, ThinkNetConfig, parse_model_config
from oxidenet.models import build_model, thinknet_from_loopnet

# Looped networks: refinement iterations per move when playing or evaluating, whatever the training
# maximum was (iteration 1 scores as well as 2-8 on puzzles and is the fastest; see docs/results.md).
PLAY_ITERATIONS = 1


@dataclass
class Checkpoint:
    """Progress stored alongside the model / optimizer / scheduler states."""

    epoch: int = 0
    """Completed epochs."""
    batch_in_epoch: int = 0
    """Batches done in the epoch in progress (non-zero for a checkpoint saved mid-epoch)."""
    step: int = 0
    best_val: float = float("inf")
    config: dict[str, Any] = field(default_factory=dict)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    progress: Checkpoint,
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else {},
            "epoch": progress.epoch,
            "batch_in_epoch": progress.batch_in_epoch,
            "step": progress.step,
            "best_val": progress.best_val,
            "config": progress.config,
        },
        path,
    )


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    device: torch.device | str = "cpu",
    scaler: torch.amp.GradScaler | None = None,
) -> Checkpoint:
    """Restores the states into the given objects (skipping those left as None) and returns the progress.
    A scaler keeps its fresh state if the checkpoint has none (saved without mixed precision)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    return Checkpoint(
        epoch=ckpt["epoch"],
        batch_in_epoch=ckpt.get("batch_in_epoch", 0),
        step=ckpt["step"],
        best_val=ckpt["best_val"],
        config=run_config(ckpt),
    )


def run_config(ckpt: Mapping[str, Any]) -> dict[str, Any]:
    """The config (its sections as plain dicts) of the run that saved a loaded checkpoint, converted if it's from
    before the sectioned configs."""
    if "config" in ckpt:
        return ckpt["config"]
    return legacy.convert(ckpt.get("args", {}), ckpt["model"])


def read_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[dict[str, Any], dict[str, Any]]:
    """(the checkpoint's contents, the `run_config` of the run that saved it)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    try:
        return ckpt, run_config(ckpt)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e


@dataclass
class InitReport:
    """What `init_weights` did with each of the model's tensors, by state_dict key."""

    loaded: list[str] = field(default_factory=list)
    """Copied as they were."""
    widened: list[str] = field(default_factory=list)
    """Grown along one dimension: the old values fill the leading slice, the new part is zero."""
    fresh: list[str] = field(default_factory=list)
    """Not in the checkpoint (a new layer or head): keep the model's own initialization."""
    reset: list[str] = field(default_factory=list)
    """In the checkpoint with a shape that can't be widened: keep the model's own initialization."""
    dropped: list[str] = field(default_factory=list)
    """In the checkpoint but not in the model: ignored."""


def init_weights(path: Path, model: torch.nn.Module) -> InitReport:
    """Starts `model` from the weights of a training checkpoint, for a new run that fine-tunes it.

    Only the weights are read: the optimizer, LR schedule and progress start fresh. The model may
    differ from the saved one:
    - a new layer or head keeps its own initialization;
    - a tensor that grew along one dimension (e.g. new input planes appended after the old ones) gets
      the old values in its leading slice and zeros elsewhere, so the new inputs start with no
      effect and the network initially behaves like the saved one.
    """
    saved = torch.load(path, map_location="cpu", weights_only=False)["model"]
    report = InitReport(dropped=sorted(k for k in saved if k not in model.state_dict()))
    with torch.no_grad():
        for key, target in model.state_dict().items():
            if key not in saved:
                report.fresh.append(key)
                continue
            old = saved[key]
            if old.shape == target.shape:
                target.copy_(old)
                report.loaded.append(key)
            elif _grew_along_one_dim(old.shape, target.shape):
                target.zero_()
                target[tuple(slice(0, n) for n in old.shape)].copy_(old)
                report.widened.append(key)
            else:
                report.reset.append(key)
    return report


def _grew_along_one_dim(old: torch.Size, new: torch.Size) -> bool:
    if len(old) != len(new):
        return False
    changed = [(o, n) for o, n in zip(old, new) if o != n]
    return len(changed) == 1 and changed[0][0] < changed[0][1]


def load_model(path: Path, device: torch.device | str = "cpu", fresh_reader: bool = False) -> torch.nn.Module:
    """The network stored in a training checkpoint, in eval mode, rebuilt from its run's settings. A LoopNet runs
    PLAY_ITERATIONS iterations; with `fresh_reader` it becomes the prior of a ThinkNet with a new reader."""
    ckpt, run = read_checkpoint(path, device)
    config = parse_model_config(run["model"])
    if fresh_reader:
        if not isinstance(config, LoopNetConfig):
            raise ValueError(f"--fresh-reader needs a LoopNet checkpoint, {path} is {config.name!r}")
        torch.manual_seed(0)
        sizes = config.model_dump(include={"dim", "heads", "enc_layers", "loop_layers"})
        model = thinknet_from_loopnet(ThinkNetConfig(**sizes, prior_iterations=PLAY_ITERATIONS), ckpt["model"])
        return model.to(device).eval()
    model = build_model(config)
    model.load_state_dict(ckpt["model"])
    if isinstance(config, LoopNetConfig):
        model.iterations = PLAY_ITERATIONS
    return model.to(device).eval()
