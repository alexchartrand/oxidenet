"""Has the network learned the rules? How often its unmasked policy picks legal moves.

    uv run python -m oxidenet.legality runs/<model>/<timestamp>/best.pt --data data/sample.oxg

The policy is read over every move slot (POLICY_SIZE), without the legal-move mask. The report shows,
for a random sample of positions from each file:

- top-1 legal: the highest-scoring slot is a legal move;
- top-5 all legal: the 5 highest-scoring slots are all legal moves, over positions with at least
  5 legal moves;
- top-5 legal share: the mean share of legal moves among those 5 slots (same positions).

Training never pushes illegal moves down (their logits are masked before the loss), so anything
above chance here is learned implicitly.

The MLP is scored on its policy head. A LoopNet's final policy only covers the legal moves it is
given, so it is legal by construction; it is scored on its bilinear prior instead (iteration 0,
from the square tokens alone), the only part of it that scores every slot.

The OTB positions come from held-out games: the checkpoint's validation split (its --val-fraction
and --min-elo). The endgame file is used whole; a run trained with --endgames has seen those games.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from oxidenet.checkpoint import load_model
from oxidenet.data import PositionSet
from oxidenet.models import LoopNet

TOP_K = 5


@dataclass
class Legality:
    positions: int
    top1: int
    """Positions whose top move is legal."""
    topk_positions: int
    """Positions with at least TOP_K legal moves."""
    topk_all: int
    """Of those, positions whose TOP_K top moves are all legal."""
    topk_legal: int
    """Of those, legal moves among their TOP_K top moves, summed."""

    def __add__(self, other: Legality) -> Legality:
        return Legality(*(a + b for a, b in zip(vars(self).values(), vars(other).values())))


@torch.inference_mode()
def unmasked_policy(model: torch.nn.Module, planes: torch.Tensor) -> torch.Tensor:
    """(N, POLICY_SIZE) logits over every move slot, with no legal-move input."""
    if isinstance(model, LoopNet):
        return model.prior(model.squares(planes))
    return model(planes)[0]


def score(logits: torch.Tensor, legal: torch.Tensor, k: int = TOP_K) -> Legality:
    """Legality counts of the top moves of `logits` (N, POLICY_SIZE) against the `legal` mask."""
    top = logits.topk(k, dim=1).indices
    hit = legal.gather(1, top)  # (N, k): is each top move legal
    enough = legal.sum(1) >= k
    return Legality(
        positions=len(logits),
        top1=int(hit[:, 0].sum()),
        topk_positions=int(enough.sum()),
        topk_all=int(hit[enough].all(1).sum()),
        topk_legal=int(hit[enough].sum()),
    )


def evaluate(model: torch.nn.Module, positions: PositionSet, n: int, batch_size: int, seed: int) -> Legality:
    """Legality over `n` positions drawn at random (without replacement) from `positions`."""
    n = min(n, len(positions))
    idx = np.sort(np.random.default_rng(seed).choice(len(positions), n, replace=False)).astype(np.uint64)
    total = Legality(0, 0, 0, 0, 0)
    for start in range(0, n, batch_size):
        planes, legal, *_ = positions.get_batch(idx[start : start + batch_size])
        logits = unmasked_policy(model, torch.from_numpy(planes).float())
        total += score(logits, torch.from_numpy(legal))
    return total


def report(results: dict[str, Legality]) -> str:
    def pct(a: int, b: int) -> str:
        return f"{100 * a / b:.1f}%" if b else "-"

    lines = [
        f"| Positions | N | Top-1 legal | N (>= {TOP_K} legal) | Top-{TOP_K} all legal | Top-{TOP_K} legal share |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(
            f"| {name} | {r.positions} | {pct(r.top1, r.positions)} | {r.topk_positions} "
            f"| {pct(r.topk_all, r.topk_positions)} | {pct(r.topk_legal, TOP_K * r.topk_positions)} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="training checkpoint (best.pt or last.pt)")
    p.add_argument("--data", type=Path, default=Path("data/otb.oxg"), help="OTB games (.oxg)")
    p.add_argument(
        "--endgames", type=Path, default=Path("data/endgames.oxg"), help="endgame games (.oxg); 'none' to skip"
    )
    p.add_argument("--positions", type=int, default=10_000, help="positions drawn from each file")
    p.add_argument("--val-fraction", type=float, default=None, help="OTB validation split (default: the checkpoint's)")
    p.add_argument("--min-elo", type=int, default=None, help="OTB Elo filter (default: the checkpoint's)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    args = p.parse_args(argv)

    torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint)
    run = torch.load(args.checkpoint, map_location="cpu", weights_only=False).get("args", {})
    val_fraction = run.get("val_fraction", 0.0) if args.val_fraction is None else args.val_fraction
    min_elo = run.get("min_elo", 0) if args.min_elo is None else args.min_elo

    sets = {}
    if val_fraction > 0:
        sets["OTB (held-out games)"] = PositionSet(args.data, min_elo=min_elo, split="val", val_fraction=val_fraction)
    else:
        sets["OTB"] = PositionSet(args.data, min_elo=min_elo)
    if str(args.endgames) != "none":
        sets["Endgames"] = PositionSet(args.endgames)

    print(
        f"{args.checkpoint}: {'LoopNet prior' if isinstance(model, LoopNet) else 'MLP policy'}, unmasked",
        file=sys.stderr,
    )
    results = {name: evaluate(model, ps, args.positions, args.batch_size, args.seed) for name, ps in sets.items()}
    print(report(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
