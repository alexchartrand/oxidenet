"""Loss and accuracy curves."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .metrics import Row

SPLITS = (("train", {"color": "C0", "alpha": 0.7}), ("val", {"color": "C1", "marker": "o"}))


def plot_curves(rows: Sequence[Row], out: Path) -> None:
    """Saves train / val policy and value losses, move accuracy and win / draw / loss accuracy
    against step to `out`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    (ax_policy, ax_value), (ax_acc, ax_wdl) = axes
    for split, style in SPLITS:
        split_rows = [r for r in rows if r["split"] == split]
        if not split_rows:
            continue

        def series(key: str, split_rows: Sequence[Row] = split_rows) -> tuple[list[float], list[float]]:
            return [r["step"] for r in split_rows], [r[key] for r in split_rows]

        ax_policy.plot(*series("policy_loss"), label=split, **style)
        ax_value.plot(*series("value_loss"), label=split, **style)
        ax_acc.plot(*series("top1"), label=f"{split} top-1", **style)
        ax_acc.plot(*series("top5"), label=f"{split} top-5", linestyle="--", **style)
        ax_wdl.plot(*series("value_acc"), label=split, **style)
    ax_policy.set(title="Policy loss", xlabel="step", ylabel="cross-entropy")
    ax_value.set(title="Value loss", xlabel="step", ylabel="cross-entropy (win / draw / loss)")
    ax_acc.set(title="Move accuracy", xlabel="step", ylabel="accuracy", ylim=(0, 1))
    ax_wdl.set(title="Result accuracy", xlabel="step", ylabel="win / draw / loss accuracy", ylim=(0, 1))
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
