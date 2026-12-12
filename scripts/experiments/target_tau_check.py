"""The policy target prior * exp(q_backup / tau) and the value target's mean, without training
(docs/backlog.md, ThinkNet step 3, phase 2a).

    uv run python scripts/experiments/target_tau_check.py runs/best.pt --data data/otb.oxg --device cuda --out target_tau.json

The network plays the lines as the trainer does (K = 4, D = 4, B = 2, the branches' prior-weighted mean)
once at every position, then every target is computed from the same q_backup:

- on the solver positions of the puzzles: puzzle accuracy of the target's argmax. As in `uci.Engine`
  a mate in one is always played; its stalemate and repetition filters are left out, so the numbers can
  differ a little from `target_puzzle_check.py`'s (prior 73.3%, softmax(q / tau) 85.2%);
- on held-out OTB positions (the trainer's validation roots): how often the argmax is the human move, the
  target's cross-entropy on the human move (the prior's own is the reference: a target far above it teaches
  the prior to forget), its KL from the prior, and z - V_prior for z = max q and z = the target's mean of q.

A diagnostic of the training targets only: at play time the reader picks the move.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oxidenet.checkpoint import load_model
from oxidenet.engine import LINE_REPETITION
from oxidenet.evaluation.puzzles import read_puzzles
from oxidenet.game import Game
from oxidenet.thinking.expand import expand, legal_slots, run_net
from oxidenet.thinking.lines import play_lines
from oxidenet.thinking.targets import line_backup, policy_targets
from oxidenet.training.thinknet import OtbRoots


@torch.inference_mode()
def backups(model, games: list[Game], args: argparse.Namespace) -> list[tuple[np.ndarray, np.ndarray, float, bool]]:
    """Per game: (prior logits, q_backup) of its legal moves, V_prior, whether a move mates at once."""
    out = []
    for start in range(0, len(games), 256):
        batch = games[start : start + 256]
        expansions = expand(model, batch, 1.0, LINE_REPETITION, args.device)
        logits, values = run_net(
            model, np.stack([g.encode() for g in batch]), np.stack([legal_slots(g) for g in batch]), args.device
        )
        la = play_lines(
            model, batch, args.lines, args.depth, LINE_REPETITION, args.device, root_logits=logits, branch=args.branch
        )
        for g, e in enumerate(expansions):
            q = line_backup(
                e.q, e.slots, la.root_move[g], la.valid[g], la.value[g], 1.0, la.reply_prob[g], args.branch_backup
            )
            mates = bool((e.terminal & (e.child_values == -1)).any())
            out.append((logits[g, : len(e.moves)], q, float(values[g]), mates))
        print(f"{len(out)}/{len(games)}", end="\r", flush=True)
    print()
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--data", type=Path, required=True, help=".oxg games (use data/sample.oxg locally)")
    p.add_argument("--roots", type=int, default=4096)
    p.add_argument("--min-elo", type=int, default=2100)
    p.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    p.add_argument("--limit", type=int, default=None, help="only the first N puzzles")
    p.add_argument("--device", default="cpu")
    p.add_argument("--lines", type=int, default=4)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--branch", type=int, default=2)
    p.add_argument("--branch-backup", choices=["min", "mean"], default="mean")
    p.add_argument("--taus", default="0.02,0.05,0.1,0.2,0.4")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    model = load_model(args.checkpoint, args.device)

    puzzles = read_puzzles(args.puzzles, args.limit)
    games, labels, owner = [], [], []
    for i, puzzle in enumerate(puzzles):
        game = Game(puzzle.fen)
        for j, move in enumerate(puzzle.moves):
            if j % 2 == 1:
                games.append(game.copy())
                labels.append(game.legal_moves().index(move))
                owner.append(i)
            game.make_move(move)
    puzzle_b = backups(model, games, args)
    roots = OtbRoots(args.data, min_elo=args.min_elo, split="val", val_fraction=0.02, min_ply=8).sample(
        args.roots, np.random.default_rng(12345)
    )
    otb_b = backups(model, [r.game for r in roots], args)
    human = [r.game.legal_moves().index(r.move) for r in roots]

    def softmax(x: np.ndarray) -> np.ndarray:
        return policy_targets(x, 1.0)

    taus = [float(t) for t in args.taus.split(",")]
    targets = {"prior": lambda pl, q: softmax(pl)}
    targets.update({f"softmax(q / {t})": lambda pl, q, t=t: policy_targets(q, t) for t in taus})
    targets.update({f"prior * exp(q / {t})": lambda pl, q, t=t: policy_targets(q, t, pl) for t in taus})
    rows = {}
    for name, target in targets.items():
        solved = np.ones(len(puzzles), bool)
        for (pl, q, _, mates), label, i in zip(puzzle_b, labels, owner):
            # Any mate in one solves the puzzle there, whatever the solution says.
            solved[i] &= mates or int(np.argmax(target(pl, q))) == label
        top1, ce, kl, dmax, dmean = [], [], [], [], []
        for (pl, q, v, _), h in zip(otb_b, human):
            t, prior = target(pl, q), softmax(pl)
            top1.append(int(np.argmax(t)) == h)
            ce.append(-np.log(max(t[h], 1e-12)))
            kl.append(float((t * (np.log(np.clip(t, 1e-12, 1)) - np.log(np.clip(prior, 1e-12, 1)))).sum()))
            dmax.append(q.max() - v)
            dmean.append((t * q).sum() - v)
        rows[name] = {
            "puzzles": float(solved.mean()), "human_top1": float(np.mean(top1)), "human_ce": float(np.mean(ce)),
            "kl_prior": float(np.mean(kl)), "z_max_bias": float(np.mean(dmax)), "z_mean_bias": float(np.mean(dmean)),
        }  # fmt: skip
    print(
        "| Target | Puzzles | Human top-1 | CE human move | KL from prior | z mean - V | z max - V |\n|---|---|---|---|---|---|---|"
    )
    for name, r in rows.items():
        print(
            f"| {name} | {100 * r['puzzles']:.1f}% | {100 * r['human_top1']:.1f}% | {r['human_ce']:.3f} | "
            f"{r['kl_prior']:.3f} | {r['z_mean_bias']:+.3f} | {r['z_max_bias']:+.3f} |"
        )
    if args.out is not None:
        args.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
