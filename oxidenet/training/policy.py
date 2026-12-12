"""Training a policy / value network on recorded games: losses, validation and the training loop."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from oxidenet.checkpoint import Checkpoint, load_checkpoint, save_checkpoint
from oxidenet.data import OxgDataset

from .metrics import History, Meter
from .plot import plot_curves


@dataclass
class Losses:
    """Outputs and losses of the network on one batch."""

    policy_logits: torch.Tensor
    """(N, POLICY_SIZE) with illegal moves masked to -inf."""
    policy_target: torch.Tensor
    """(N,) index of the move played."""
    value_logits: torch.Tensor
    """(N, 3) win / draw / loss logits for the side to move."""
    value_target: torch.Tensor
    """(N,) game result class for the side to move (WIN, DRAW or LOSS)."""
    policy: torch.Tensor
    value: torch.Tensor
    moves_left: torch.Tensor
    """Huber loss of the moves-left head on the move played, over positions of games that end in
    mate (0 without the head or without such positions)."""
    total: torch.Tensor
    """policy + value_weight * value + moves_left_weight * moves_left: the loss that is minimised."""

    def detach(self) -> Losses:
        return Losses(*(t.detach() for t in vars(self).values()))


def moves_left_loss(moves_left: torch.Tensor, policy_target: torch.Tensor, mate_plies: torch.Tensor) -> torch.Tensor:
    """Huber loss of the moves-left outputs `moves_left` (K, N, POLICY_SIZE) at the move played
    against log(1 + plies to mate after it), over the positions of games that end in mate."""
    mated = mate_plies > 0
    pred = moves_left.gather(2, policy_target.expand(moves_left.shape[0], -1)[..., None]).squeeze(2)
    if not mated.any():
        return pred.sum() * 0.0  # keeps the graph (and every parameter's gradient) defined
    target = torch.log1p((mate_plies[mated] - 1).float())
    return F.smooth_l1_loss(pred[:, mated], target.expand(pred.shape[0], -1))


def compute_losses(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    value_weight: float = 1.0,
    amp: bool = False,
    moves_left_weight: float = 0.0,
) -> Losses:
    """Policy cross-entropy over legal moves, plus value cross-entropy over the game result.

    If the model has a moves-left head (a third output that isn't None), its loss (see
    `moves_left_loss`) is added with `moves_left_weight`.

    The model is called as `model(planes, legal)`. It may return one output per refinement
    iteration stacked on a leading axis ((K, N, POLICY_SIZE) and (K, N, 3), LoopNet in training
    mode): the losses are then averaged over the K iterations (deep supervision) and the logits
    kept for the metrics are the last iteration's.

    With `amp` (CUDA only), the network runs in float16 autocast; the losses are computed in float32.
    """
    planes = batch["planes"].to(device, non_blocking=True).float()
    legal = batch["legal"].to(device, non_blocking=True)
    policy_target = batch["policy"].to(device, non_blocking=True)
    # Result for the side to move: 1 win, 0 draw, -1 loss -> classes WIN (0), DRAW (1), LOSS (2).
    value_target = 1 - batch["value"].to(device, non_blocking=True).long()
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
        policy_logits, value_logits, moves_left = model(planes, legal)
    policy_logits, value_logits = policy_logits.float(), value_logits.float()
    if policy_logits.dim() == 2:
        policy_logits, value_logits = policy_logits[None], value_logits[None]
        moves_left = None if moves_left is None else moves_left[None]
    steps = policy_logits.shape[0]
    policy_logits = policy_logits.masked_fill(~legal, float("-inf"))
    p_loss = F.cross_entropy(policy_logits.flatten(0, 1), policy_target.repeat(steps))
    v_loss = F.cross_entropy(value_logits.flatten(0, 1), value_target.repeat(steps))
    if moves_left is None:
        ml_loss = torch.zeros((), device=device)
    else:
        mate_plies = batch["mate_plies"].to(device, non_blocking=True)
        ml_loss = moves_left_loss(moves_left.float(), policy_target, mate_plies)
    return Losses(
        policy_logits[-1],
        policy_target,
        value_logits[-1],
        value_target,
        p_loss,
        v_loss,
        ml_loss,
        p_loss + value_weight * v_loss + moves_left_weight * ml_loss,
    )


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 0,
    value_weight: float = 1.0,
    amp: bool = False,
    moves_left_weight: float = 0.0,
) -> dict[str, float]:
    """Loss and accuracy over `loader` (its first `max_batches` batches if non-zero), in eval mode."""
    was_training = model.training
    model.eval()
    meter = Meter()
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        meter.update(compute_losses(model, batch, device, value_weight, amp, moves_left_weight))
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
    value_weight: float = 0.5
    """Weight of the value loss in the total loss (policy loss + value_weight * value loss)."""
    moves_left_weight: float = 0.0
    """Weight of the moves-left loss (used only if the model has a moves-left head)."""
    num_workers: int = 0
    """DataLoader worker processes preparing training batches in the background (0: in the main process)."""
    amp: bool = True
    """Mixed precision on CUDA: float16 autocast with a gradient scaler (ignored on CPU)."""
    save_every: int = 0
    """Also save last.pt every N steps, so an interrupted epoch resumes where it stopped (0: only at epoch end)."""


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
        # Workers are restarted each epoch (no persistent_workers) so they pick up set_epoch()'s new shuffle.
        self.train_loader = DataLoader(
            self.train_ds, batch_size=None, pin_memory=pin, num_workers=self.config.num_workers
        )
        self.val_loader = DataLoader(self.val_ds, batch_size=None, pin_memory=pin)
        self.steps_per_epoch = len(self.train_ds)
        total = self.config.epochs * self.steps_per_epoch
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, warmup_cosine(self.config.warmup_steps, total)
        )
        self.amp = self.config.amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp)
        self.progress = Checkpoint(config=self.run_args)
        self.out.mkdir(parents=True, exist_ok=True)
        self.history = History.load(self.out / "metrics.csv")

    def resume(self, path: Path) -> None:
        progress = load_checkpoint(path, self.model, self.optimizer, self.scheduler, self.device, self.scaler)
        progress.config = self.run_args
        self.progress = progress
        self.history.truncate(progress.step)

    def save(self, name: str) -> None:
        save_checkpoint(self.out / name, self.model, self.optimizer, self.scheduler, self.progress, self.scaler)

    def validate(self, epoch: float) -> dict[str, float]:
        """Evaluates on the validation set, logs and plots, and saves best.pt on a new best total loss."""
        p = self.progress
        metrics = evaluate(
            self.model,
            self.val_loader,
            self.device,
            self.config.max_val_batches,
            self.config.value_weight,
            self.amp,
            self.config.moves_left_weight,
        )
        self.history.add("val", p.step, epoch, metrics, time=time.time())
        plot_curves(self.history.rows, self.out / "curves.png")
        improved = metrics["loss"] < p.best_val
        if improved:
            p.best_val = metrics["loss"]
            self.save("best.pt")
        print(
            f"  val   step {p.step:>7} | loss {metrics['loss']:.4f} | policy {metrics['policy_loss']:.4f} "
            f"| value {metrics['value_loss']:.4f} | moves left {metrics['moves_left_loss']:.4f} "
            f"| top1 {metrics['top1']:.3f} | top5 {metrics['top5']:.3f} "
            f"| wdl acc {metrics['value_acc']:.3f}{'  *best*' if improved else ''}"
        )
        return metrics

    def train_step(self, batch: dict[str, torch.Tensor]) -> Losses:
        cfg = self.config
        losses = compute_losses(self.model, batch, self.device, cfg.value_weight, self.amp, cfg.moves_left_weight)
        self.optimizer.zero_grad(set_to_none=True)
        # The scaler is a pass-through when amp is off.
        self.scaler.scale(losses.total).backward()
        if self.config.grad_clip:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.progress.step += 1
        return losses.detach()

    def train_epoch(self, epoch: int) -> None:
        cfg, p = self.config, self.progress
        start = p.batch_in_epoch
        self.train_ds.set_epoch(epoch, start)
        meter, t0 = Meter(), time.time()
        for i, batch in enumerate(self.train_loader, start):
            meter.update(self.train_step(batch))
            at = epoch + (i + 1) / self.steps_per_epoch

            if p.step % cfg.log_every == 0:
                m = meter.summary()
                lr = self.scheduler.get_last_lr()[0]
                rate = meter.n / (time.time() - t0)
                self.history.add("train", p.step, at, m, lr=lr, time=time.time())
                print(
                    f"epoch {epoch + 1}/{cfg.epochs} step {p.step:>7} | loss {m['loss']:.4f} "
                    f"| policy {m['policy_loss']:.4f} | value {m['value_loss']:.4f} "
                    f"| moves left {m['moves_left_loss']:.4f} | top1 {m['top1']:.3f} "
                    f"| lr {lr:.2e} | {rate:,.0f} pos/s"
                )
                meter, t0 = Meter(), time.time()

            if cfg.val_every and p.step % cfg.val_every == 0:
                self.validate(at)

            if cfg.save_every and p.step % cfg.save_every == 0:
                p.batch_in_epoch = i + 1
                self.save("last.pt")
                print(f"  saved last.pt at step {p.step}")

    def fit(self) -> float:
        """Trains up to `config.epochs`, from wherever a resumed checkpoint left off.

        last.pt is saved at epoch boundaries and every `config.save_every` steps; resuming
        continues the interrupted epoch after its last saved batch. Returns the best validation loss.
        """
        self.model.train()
        for epoch in range(self.progress.epoch, self.config.epochs):
            self.train_epoch(epoch)
            self.progress.epoch = epoch + 1
            self.progress.batch_in_epoch = 0
            self.validate(epoch + 1)
            self.save("last.pt")
        return self.progress.best_val
