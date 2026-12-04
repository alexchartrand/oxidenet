"""The training loop."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from oxidenet.data import OxgDataset

from .checkpoint import Checkpoint, load_checkpoint, save_checkpoint
from .metrics import History, Meter
from .plot import plot_curves


def policy_loss(
    model: torch.nn.Module, batch: dict[str, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(masked logits, target move indices, cross-entropy loss) for one batch."""
    planes = batch["planes"].to(device, non_blocking=True).float()
    legal = batch["legal"].to(device, non_blocking=True)
    target = batch["policy"].to(device, non_blocking=True)
    logits = model(planes).masked_fill(~legal, float("-inf"))
    return logits, target, F.cross_entropy(logits, target)


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, max_batches: int = 0) -> dict[str, float]:
    """Loss and accuracy over `loader` (its first `max_batches` batches if non-zero), in eval mode."""
    was_training = model.training
    model.eval()
    meter = Meter()
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        meter.update(*policy_loss(model, batch, device))
    model.train(was_training)
    return meter.summary()


def warmup_cosine(warmup: int, total: int) -> Callable[[int], float]:
    """LR factor for LambdaLR: linear warmup over `warmup` steps, then cosine decay to 0 at `total`."""

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.5 * (1 + math.cos(math.pi * progress))

    return factor


@dataclass
class TrainConfig:
    epochs: int = 10
    val_every: int = 0
    """Also validate every N steps (0: only at epoch end)."""
    max_val_batches: int = 0
    """Cap on validation batches (0: all)."""
    log_every: int = 100
    warmup_steps: int = 500
    grad_clip: float = 1.0
    """Max gradient norm (0: off)."""


@dataclass
class Trainer:
    """Trains `model` on `train_ds`, validating on `val_ds` and writing everything to `out`:
    last.pt / best.pt checkpoints, metrics.csv and curves.png."""

    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    train_ds: OxgDataset
    val_ds: OxgDataset
    out: Path
    device: torch.device
    config: TrainConfig = field(default_factory=TrainConfig)
    run_args: dict = field(default_factory=dict)
    """Saved in checkpoints to record how the run was launched."""

    def __post_init__(self) -> None:
        pin = self.device.type == "cuda"
        self.train_loader = DataLoader(self.train_ds, batch_size=None, pin_memory=pin)
        self.val_loader = DataLoader(self.val_ds, batch_size=None, pin_memory=pin)
        self.steps_per_epoch = len(self.train_ds)
        total = self.config.epochs * self.steps_per_epoch
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, warmup_cosine(self.config.warmup_steps, total)
        )
        self.progress = Checkpoint(config=self.run_args)
        self.out.mkdir(parents=True, exist_ok=True)
        self.history = History.load(self.out / "metrics.csv")

    def resume(self, path: Path) -> None:
        progress = load_checkpoint(path, self.model, self.optimizer, self.scheduler, self.device)
        progress.config = self.run_args
        self.progress = progress

    def save(self, name: str) -> None:
        save_checkpoint(self.out / name, self.model, self.optimizer, self.scheduler, self.progress)

    def validate(self, epoch: float) -> dict[str, float]:
        """Evaluates on the validation set, logs and plots, and saves best.pt on a new best loss."""
        p = self.progress
        metrics = evaluate(self.model, self.val_loader, self.device, self.config.max_val_batches)
        self.history.add("val", p.step, epoch, metrics, time=time.time())
        plot_curves(self.history.rows, self.out / "curves.png")
        improved = metrics["loss"] < p.best_val
        if improved:
            p.best_val = metrics["loss"]
            self.save("best.pt")
        print(
            f"  val   step {p.step:>7} | loss {metrics['loss']:.4f} | top1 {metrics['top1']:.3f} "
            f"| top5 {metrics['top5']:.3f}{'  *best*' if improved else ''}"
        )
        return metrics

    def train_step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, target, loss = policy_loss(self.model, batch, self.device)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.config.grad_clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        self.scheduler.step()
        self.progress.step += 1
        return logits.detach(), target, loss.detach()

    def train_epoch(self, epoch: int) -> None:
        cfg, p = self.config, self.progress
        self.train_ds.set_epoch(epoch)
        meter, t0 = Meter(), time.time()
        for i, batch in enumerate(self.train_loader):
            meter.update(*self.train_step(batch))
            at = epoch + (i + 1) / self.steps_per_epoch

            if p.step % cfg.log_every == 0:
                m = meter.summary()
                lr = self.scheduler.get_last_lr()[0]
                rate = meter.n / (time.time() - t0)
                self.history.add("train", p.step, at, m, lr=lr, time=time.time())
                print(
                    f"epoch {epoch + 1}/{cfg.epochs} step {p.step:>7} | loss {m['loss']:.4f} "
                    f"| top1 {m['top1']:.3f} | lr {lr:.2e} | {rate:,.0f} pos/s"
                )
                meter, t0 = Meter(), time.time()

            if cfg.val_every and p.step % cfg.val_every == 0:
                self.validate(at)

    def fit(self) -> float:
        """Trains up to `config.epochs`, from wherever a resumed checkpoint left off.

        last.pt is saved at epoch boundaries, so resuming restarts the interrupted epoch.
        Returns the best validation loss.
        """
        self.model.train()
        for epoch in range(self.progress.epoch, self.config.epochs):
            self.train_epoch(epoch)
            self.progress.epoch = epoch + 1
            self.validate(epoch + 1)
            self.save("last.pt")
        return self.progress.best_val
