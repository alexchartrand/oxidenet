"""Loss and accuracy curves."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .metrics import Row


def plot_curves(rows: Sequence[Row], out: Path) -> None:
    """Saves train / val loss and top-1 / top-5 accuracy against step to `out`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    for split, style in (("train", {"color": "C0", "alpha": 0.7}), ("val", {"color": "C1", "marker": "o"})):
        split_rows = [r for r in rows if r["split"] == split]
        if not split_rows:
            continue
        steps = [r["step"] for r in split_rows]
        ax_loss.plot(steps, [r["loss"] for r in split_rows], label=split, **style)
        ax_acc.plot(steps, [r["top1"] for r in split_rows], label=f"{split} top-1", **style)
        ax_acc.plot(steps, [r["top5"] for r in split_rows], label=f"{split} top-5", linestyle="--", **style)
    ax_loss.set(title="Policy loss", xlabel="step", ylabel="cross-entropy")
    ax_acc.set(title="Move accuracy", xlabel="step", ylabel="accuracy", ylim=(0, 1))
    for ax in (ax_loss, ax_acc):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
