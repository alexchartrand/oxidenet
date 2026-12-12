"""Is the lines' backup target better than the prior? Puzzle accuracy of the backup target's argmax
(docs/backlog.md, ThinkNet step 3, phase 1).

    uv run python scripts/experiments/target_puzzle_check.py runs/best.pt --device cuda --limit 2000 --out target_puzzles.json

A LoopNet (or ThinkNet) plays the lines as the trainer does (`training.thinknet.root_samples`): every legal move's
child (the 1-ply q), K root lines of D plies split on the opponent's top-B replies at ply 2, the branches
combined by the min or the prior-weighted mean (`targets.line_backup`), the 1-ply q for moves without
lines. The engine plays argmax_a q_backup(a) (`uci.Engine`'s rules otherwise: a mate in one is always
played, no moves-left head). Rows: the prior alone, D = 1 (the 1-ply argmax; B plays no part), then
B = 1 / B = 2 min / B = 2 mean at each D > 1. Gamma 1, as in the trainer's default.

This is a diagnostic of the training target only: at play time the reader picks the move.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from oxidenet.checkpoint import load_model
from oxidenet.engine import LINE_REPETITION, Engine, ThinkOptions
from oxidenet.evaluation.puzzles import read_puzzles, report, solve_all
from oxidenet.game import Game
from oxidenet.thinking.expand import expand, legal_slots, run_net
from oxidenet.thinking.lines import play_lines
from oxidenet.thinking.targets import line_backup


class TargetEngine(Engine):
    """`Engine` whose move is the argmax of the backup target instead of a policy."""

    def __init__(self, model, device, *, lines: int, depth: int, branch: int, how: str, gamma: float) -> None:
        super().__init__(model, device, moves_left_margin=0, think_options=ThinkOptions(memory="prior"))
        self.lines, self.depth, self.branch, self.how, self.gamma = lines, depth, branch, how, gamma

    @torch.inference_mode()
    def evaluate(self, games: list[Game]) -> list[tuple[torch.Tensor, float, None]]:
        net = self.model
        expansions = expand(net, games, self.gamma, LINE_REPETITION, self.device)
        planes = np.stack([g.encode() for g in games])
        logits, _ = run_net(net, planes, np.stack([legal_slots(g) for g in games]), self.device)
        la = play_lines(
            net, games, self.lines, self.depth, LINE_REPETITION, self.device, root_logits=logits, branch=self.branch
        )
        out = []
        for g, e in enumerate(expansions):
            q = line_backup(
                e.q, e.slots, la.root_move[g], la.valid[g], la.value[g], self.gamma, la.reply_prob[g], self.how
            )
            out.append((torch.from_numpy(q), float(q.max()), None))
        return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lines", type=int, default=4)
    p.add_argument("--depths", default="1,2,4,8")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=None, help="JSON: accuracy per row and per-puzzle results")
    args = p.parse_args(argv)

    model = load_model(args.checkpoint, args.device)
    puzzles = read_puzzles(args.puzzles, args.limit)
    pairs = [(q.fen, q.moves) for q in puzzles]

    rows: list[tuple[str, Engine]] = [
        ("prior", Engine(model, args.device, moves_left_margin=0, think_options=ThinkOptions(memory="prior")))
    ]
    for d in (int(x) for x in args.depths.split(",")):
        variants = (
            [("B=1", 1, "min")] if d == 1 else [("B=1", 1, "min"), ("B=2 min", 2, "min"), ("B=2 mean", 2, "mean")]
        )
        for name, b, how in variants:
            rows.append(
                (
                    f"D={d} {name}",
                    TargetEngine(model, args.device, lines=args.lines, depth=d, branch=b, how=how, gamma=args.gamma),
                )
            )

    results: dict[str, dict] = {}
    for name, engine in rows:
        start = time.monotonic()
        solved: list[bool] = []
        for first in range(0, len(pairs), args.batch):
            solved += solve_all(engine, pairs[first : first + args.batch])
        secs = time.monotonic() - start
        acc = float(np.mean(solved))
        results[name] = {"accuracy": acc, "seconds": secs, "solved": [int(s) for s in solved]}
        print(f"{name:16s} {100 * acc:5.1f}%  ({secs:.0f}s)", flush=True)
        if args.out is not None:
            args.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "rows": results}))

    prior = np.array(results["prior"]["solved"])
    print("\n| Target | Solved | vs prior (won / lost) |\n|---|---|---|")
    for name, r in results.items():
        s = np.array(r["solved"])
        print(
            f"| {name} | {100 * r['accuracy']:.1f}% | {int(((s == 1) & (prior == 0)).sum())} / "
            f"{int(((s == 0) & (prior == 1)).sum())} |"
        )
    best = max(results, key=lambda k: results[k]["accuracy"])
    print(f"\nBest: {best}\n" + report(puzzles, [bool(x) for x in results[best]["solved"]]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
