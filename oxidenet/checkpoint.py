"""Saving and restoring networks and training state."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from oxidenet.models import MLP, build_model, thinknet_from_loopnet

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
    """The network stored in a training checkpoint, in eval mode. A LoopNet is rebuilt from the run's
    saved settings and runs PLAY_ITERATIONS iterations (with `fresh_reader`, it becomes the prior of a
    ThinkNet with a new reader); a ThinkNet is rebuilt from its run's settings; an MLP's layer sizes are
    read from the weights."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state, args = ckpt["model"], ckpt.get("args", {})
    if fresh_reader:
        if args.get("model") != "loopnet":
            raise ValueError(f"--fresh-reader needs a LoopNet checkpoint, {path} is {args.get('model', 'mlp')!r}")
        torch.manual_seed(0)
        model, _ = thinknet_from_loopnet(args, state, prior_iterations=PLAY_ITERATIONS)
        return model.to(device).eval()
    if args.get("model") == "thinknet":
        model = build_model(args)
        model.load_state_dict(state)
        return model.to(device).eval()
    if args.get("model") == "loopnet":
        model = build_model(args)
        model.load_state_dict(state)
        model.iterations = PLAY_ITERATIONS
        return model.to(device).eval()
    if "value.0.weight" not in state:
        raise ValueError(f"{path} was saved before the value head was added: retrain it")
    trunk = [k for k in state if k.startswith("trunk.") and k.endswith(".weight")]
    model = MLP(
        hidden=state["policy.weight"].shape[1],
        depth=len(trunk),
        value_hidden=state["value.0.weight"].shape[0],
        moves_left="moves_left.weight" in state,
    )
    model.load_state_dict(state)
    return model.to(device).eval()
