"""Running metrics during training and their history on disk."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import torch

Row = dict[str, float | str]


@dataclass
class Meter:
    """Running sums of policy loss and top-1 / top-5 accuracy."""

    loss: float = 0.0
    top1: float = 0.0
    top5: float = 0.0
    n: int = 0

    def update(self, logits: torch.Tensor, target: torch.Tensor, loss: torch.Tensor) -> None:
        k = len(target)
        top5 = logits.topk(5, dim=1).indices
        self.loss += loss.item() * k
        self.top1 += (top5[:, 0] == target).sum().item()
        self.top5 += (top5 == target[:, None]).any(dim=1).sum().item()
        self.n += k

    def summary(self) -> dict[str, float]:
        n = max(self.n, 1)
        return {"loss": self.loss / n, "top1": self.top1 / n, "top5": self.top5 / n}


@dataclass
class History:
    """Metric rows, each appended to a CSV file as it comes."""

    path: Path
    rows: list[Row] = field(default_factory=list)
    FIELDS = ("split", "step", "epoch", "loss", "top1", "top5", "lr", "time")

    @classmethod
    def load(cls, path: Path) -> History:
        """History from `path`, which may not exist yet."""
        history = cls(path)
        if path.exists():
            with path.open() as f:
                for r in csv.DictReader(f):
                    history.rows.append({k: v if k == "split" else float(v) for k, v in r.items() if v != ""})
        return history

    def add(self, split: str, step: int, epoch: float, metrics: dict[str, float], **extra: float) -> None:
        row: Row = {"split": split, "step": step, "epoch": round(epoch, 4), **metrics, **extra}
        self.rows.append(row)
        new = not self.path.exists()
        with self.path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
