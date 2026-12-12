"""Running metrics during training and their history on disk."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .trainer import Losses

Row = dict[str, float | str]


@dataclass
class Meter:
    """Running sums of the losses, top-1 / top-5 move accuracy and win / draw / loss accuracy."""

    loss: float = 0.0
    policy_loss: float = 0.0
    value_loss: float = 0.0
    moves_left_loss: float = 0.0
    top1: float = 0.0
    top5: float = 0.0
    value_acc: float = 0.0
    n: int = 0

    def update(self, losses: Losses) -> None:
        target = losses.policy_target
        k = len(target)
        top5 = losses.policy_logits.topk(5, dim=1).indices
        self.loss += losses.total.item() * k
        self.policy_loss += losses.policy.item() * k
        self.value_loss += losses.value.item() * k
        self.moves_left_loss += losses.moves_left.item() * k
        self.top1 += (top5[:, 0] == target).sum().item()
        self.top5 += (top5 == target[:, None]).any(dim=1).sum().item()
        self.value_acc += (losses.value_logits.argmax(dim=1) == losses.value_target).sum().item()
        self.n += k

    def summary(self) -> dict[str, float]:
        n = max(self.n, 1)
        return {
            "loss": self.loss / n,
            "policy_loss": self.policy_loss / n,
            "value_loss": self.value_loss / n,
            "moves_left_loss": self.moves_left_loss / n,
            "top1": self.top1 / n,
            "top5": self.top5 / n,
            "value_acc": self.value_acc / n,
        }


@dataclass
class History:
    """Metric rows, each appended to a CSV file as it comes."""

    path: Path
    rows: list[Row] = field(default_factory=list)
    FIELDS = (
        "split",
        "step",
        "epoch",
        "loss",
        "policy_loss",
        "value_loss",
        "top1",
        "top5",
        "value_acc",
        "lr",
        "time",
        "moves_left_loss",
    )

    @classmethod
    def load(cls, path: Path) -> History:
        """History from `path`, which may not exist yet."""
        history = cls(path)
        if path.exists():
            with path.open() as f:
                reader = csv.DictReader(f)
                for r in reader:
                    history.rows.append({k: v if k == "split" else float(v) for k, v in r.items() if v != ""})
            # Written before a column was added: rewrite it with the current columns so new rows line up.
            if reader.fieldnames is not None and tuple(reader.fieldnames) != cls.FIELDS:
                history._rewrite()
        return history

    def _rewrite(self) -> None:
        with self.path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.rows)

    def truncate(self, step: int) -> None:
        """Drops the rows logged after `step` (by a run resumed from a checkpoint at `step`) and rewrites the file."""
        kept = [r for r in self.rows if float(r["step"]) <= step]
        if len(kept) == len(self.rows):
            return
        self.rows = kept
        self._rewrite()

    def add(self, split: str, step: int, epoch: float, metrics: dict[str, float], **extra: float) -> None:
        row: Row = {"split": split, "step": step, "epoch": round(epoch, 4), **metrics, **extra}
        self.rows.append(row)
        new = not self.path.exists()
        with self.path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
