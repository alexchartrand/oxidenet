"""Saving and restoring training state."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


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
            "args": progress.config,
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
        config=ckpt.get("args", {}),
    )


def read_run_args(path: Path) -> dict[str, Any]:
    """The command-line settings a checkpoint was saved with ({} if it has none)."""
    return torch.load(path, map_location="cpu", weights_only=False).get("args", {})
