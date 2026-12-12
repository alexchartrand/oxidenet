"""ThinkNet on full chess, warm-started from a LoopNet (docs/backlog.md, "Step 3: warm start on full games").

    uv run python -m oxidenet.thinktrain --init-from runs/loopnet/<run>/best.pt --data data/otb.oxg \\
        --device cuda --branch 2 --branch-backup mean --wide

No games are played. Each generation:

1. N root positions: human positions from the .oxg file (train split, replayed from the game's start so
   that repetitions see the history) and, with --puzzles, a --puzzle-fraction of Lichess puzzle positions
   where the solver is to move.
2. With the current network: every legal move's child (the 1-ply q, and the children the reader sees
   with --wide), then K lines of D plies from each root, split on the opponent's top-B replies at ply 2
   (`sandbox.thinker.play_lines`).
3. Targets (`sandbox.buffer.make_samples`, value target "backup"): q_backup per root move, the lines'
   ends combined over the branches by --branch-backup (min, or the prior-weighted mean), the 1-ply q for
   moves without lines; policy target softmax(q_backup / tau), or prior * exp(q_backup / tau) with
   --target-prior; value target z = max q_backup, or its mean under the policy target with --value-target
   mean. Into a replay buffer of the last --buffer-generations.
4. Training (`train_losses`): the reader's final policy toward the backup target, the prior distilled
   from the final policy (detached), both values toward z. Anchors against drift: cross-entropy of the
   prior on the human move (--human-weight) and of the prior value on the game result (--result-weight),
   on the batch's OTB roots, or with --anchor-batch N on N fresh OTB positions per step (they need no
   lines; a few thousand reused roots are memorised); cross-entropy of the final policy on the puzzle solution move (--puzzle-weight,
   puzzle roots only; 0 by default). During the first --freeze-prior generations only the reader trains
   (the LoopNet's weights, so the prior and the targets' values, stay fixed).
5. Evaluation, also before training (generation 0), on fixed held-out OTB roots (val split): the losses, top-1 agreement with the human move
   (prior and final), and the drift of the targets, mean z - V_prior, and the mean V_prior itself (inflation: it
   should stay put); with --eval-puzzles, puzzle
   accuracy of the prior and of the thinker (with and without its memory).

The backup target's argmax is a training target only: at play time the reader picks the move.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from oxidenet.data import PositionSet
from oxidenet.game import Game
from oxidenet.models import (
    Lines,
    ThinkNet,
    build_model,
    expected_score,
    thinknet_from_loopnet,
)
from oxidenet.sandbox.__main__ import value_wdl
from oxidenet.sandbox.actor import (
    Position,
    Trajectory,
    dense_legal,
    expand,
    legal_slots,
    run_net,
)
from oxidenet.sandbox.buffer import ReplayBuffer, Samples, make_samples, to_batch
from oxidenet.sandbox.thinker import children, per_slot, play_lines

OTB, PUZZLE = 0, 1
"""Where a root comes from (`Samples.source`)."""


@dataclass
class Root:
    game: Game
    move: str
    """The labelled move: the human move played (OTB) or the solution move (puzzle)."""
    result: float
    """The game's result for the side to move (OTB; 0 for puzzles)."""
    source: int


class OtbRoots:
    """Random positions of an .oxg file, at least `min_ply` plies into their game."""

    def __init__(self, path: Path, *, min_elo: int, split: str, val_fraction: float, min_ply: int) -> None:
        self.positions = PositionSet(path, min_elo=min_elo, split=split, val_fraction=val_fraction)
        self.min_ply = min_ply
        if not len(self.positions):
            raise ValueError(f"no positions in {path} ({split} split, min Elo {min_elo})")

    def sample(self, n: int, rng: np.random.Generator) -> list[Root]:
        roots: list[Root] = []
        for _ in range(100):
            if len(roots) >= n:
                break
            idx = np.sort(rng.integers(0, len(self.positions), 2 * (n - len(roots)))).astype(np.uint64)
            results = self.positions.get_batch(idx)[4]
            for (game, move), result in zip(self.positions.games(idx.tolist()), results):
                if game.ply >= self.min_ply and len(roots) < n:
                    roots.append(Root(game, move, float(result), OTB))
        if len(roots) < n:
            raise ValueError(f"too few positions with ply >= {self.min_ply}")
        rng.shuffle(roots)  # type: ignore[arg-type]
        return roots


def puzzle_roots(path: Path, limit: int | None = None) -> list[Root]:
    """Every position of the puzzles in a Lichess-format CSV where the solver is to move (after the
    opponent's first move, then after each of its replies), with the solution move."""
    from oxidenet.puzzles import read_puzzles

    roots = []
    for puzzle in read_puzzles(path, limit):
        game = Game(puzzle.fen)
        for i, move in enumerate(puzzle.moves):
            if i % 2 == 1:
                roots.append(Root(game.copy(), move, 0.0, PUZZLE))
            game.make_move(move)
    return roots


@torch.inference_mode()
def root_samples(
    model: ThinkNet,
    roots: list[Root],
    *,
    lines: int,
    depth: int,
    branch: int,
    wide: bool,
    gamma: float,
    tau: float,
    branch_backup: str,
    repetition: int,
    device: torch.device | str,
    target_prior: bool = False,
    value_target: str = "max",
    chunk: int = 256,
) -> Samples:
    """The training samples of `roots`: their lines played by `model` and the backup targets (the policy
    target keeps the prior with `target_prior`; z the "max" of q_backup or its "mean" under that target)."""
    model.eval()
    parts = []
    for start in range(0, len(roots), chunk):
        batch = roots[start : start + chunk]
        games = [r.game for r in batch]
        expansions = expand(model, games, gamma, repetition, device)
        planes = np.stack([g.encode() for g in games])
        logits, values = run_net(model, planes, np.stack([legal_slots(g) for g in games]), device)
        line_arrays = play_lines(model, games, lines, depth, repetition, device, root_logits=logits, branch=branch)
        if wide:
            line_arrays.child_slot, line_arrays.child_value, line_arrays.child_result = children(expansions)
        trajs = []
        for row, (root, e) in enumerate(zip(batch, expansions)):
            traj = Trajectory(start_fen=root.game.fen(), endgame="otb" if root.source == OTB else "puzzle")
            traj.positions.append(
                Position(
                    planes=planes[row],
                    slots=e.slots.astype(np.int16),
                    q=e.q,
                    value=float(values[row]),
                    move=e.moves.index(root.move),
                    lines=line_arrays[row],
                    prior_logits=logits[row, : len(e.moves)] if target_prior else None,
                )
            )
            trajs.append(traj)
        samples = make_samples(
            trajs,
            gamma=gamma,
            value_target="backup-mean" if value_target == "mean" else "backup",
            tau=tau,
            branch_backup=branch_backup,
        )
        samples.result = np.array([r.result for r in batch], np.float32)
        samples.source = np.array([r.source for r in batch], np.int8)
        parts.append(samples)
    return Samples.concat(parts)


def train_losses(
    model: ThinkNet,
    batch: dict[str, torch.Tensor],
    device: torch.device | str,
    *,
    branch: int,
    line_grad: bool = False,
    final_target: str = "backup",
    puzzle_value: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """(losses, statistics). Losses: "final_policy" (cross-entropy toward the backup target, or the 1-ply
    target with `final_target` "1ply"), "prior_policy" (toward the final policy, detached),
    "final_value" and "prior_value" (toward z; over OTB roots only with `puzzle_value` False: the side to move
    nearly always wins a puzzle, which teaches the value that having the move is good), the anchors "human" (prior on the human move), "result"
    (prior value on the game result) over OTB roots and "puzzle" (final policy on the solution move) over
    puzzle roots (0 when the batch has none). Statistics (per root): prior_top1 / final_top1, the labelled
    move is the top move; v_prior; drift, z - V_prior; z."""
    slots = batch["slots"].to(device)
    wide = batch["child_value"].shape[1] > 0
    lines = Lines(
        batch["line_planes"],
        batch["line_move"],
        batch["line_valid"],
        batch["line_result"],
        batch["line_value"],
        branch,
        batch["slots"] if wide else None,
        batch["child_value"] if wide else None,
        batch["child_result"] if wide else None,
    ).to(device)
    prior, prior_v, final, final_v = model.read(
        batch["planes"].to(device).float(), dense_legal(slots), lines, line_grad=line_grad
    )
    legal = slots >= 0
    logp_prior = torch.where(legal, torch.log_softmax(per_slot(prior, slots).float(), -1), 0.0)
    logp_final = torch.where(legal, torch.log_softmax(per_slot(final, slots).float(), -1), 0.0)
    target = batch["backup_policy" if final_target == "backup" else "policy"].to(device)
    z = batch["value"].to(device)
    wdl = value_wdl(z)
    move = batch["move"].to(device)
    source = batch["source"].to(device)
    otb, puzzle = source == OTB, source == PUZZLE
    valued = torch.ones_like(otb) if puzzle_value else otb

    def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (x * mask).sum() / mask.sum().clamp(min=1)

    log_prior_v = torch.log_softmax(prior_v.float(), -1)
    result_wdl = value_wdl(batch["result"].to(device))
    losses = {
        "final_policy": -(target * logp_final).sum(-1).mean(),
        "prior_policy": -(logp_final.detach().exp() * logp_prior).sum(-1).mean(),
        "final_value": masked_mean(-(wdl * torch.log_softmax(final_v.float(), -1)).sum(-1), valued),
        "prior_value": masked_mean(-(wdl * log_prior_v).sum(-1), valued),
        "human": masked_mean(-logp_prior.gather(1, move[:, None]).squeeze(1), otb),
        "result": masked_mean(-(result_wdl * log_prior_v).sum(-1), otb),
        "puzzle": masked_mean(-logp_final.gather(1, move[:, None]).squeeze(1), puzzle),
    }
    with torch.no_grad():
        stats = {
            # Top move among the legal ones (the padding's log-probabilities are 0, above every legal one).
            "prior_top1": (logp_prior.masked_fill(~legal, -math.inf).argmax(-1) == move).float(),
            "final_top1": (logp_final.masked_fill(~legal, -math.inf).argmax(-1) == move).float(),
            "v_prior": expected_score(prior_v.float()),
            "drift": z - expected_score(prior_v.float()),
            "z": z,
            "source": source,
        }
    return losses, stats


def anchor_losses(
    model: ThinkNet, positions: PositionSet, n: int, rng: np.random.Generator, device: torch.device | str
) -> dict[str, torch.Tensor]:
    """The "human" and "result" anchors of `train_losses` on `n` random positions of `positions`."""
    idx = np.sort(rng.integers(0, len(positions), n)).astype(np.uint64)
    planes, legal, _, move, result, *_ = positions.get_batch(idx)
    policy, value, _ = model(torch.from_numpy(planes).to(device).float(), torch.from_numpy(legal).to(device))
    wdl = value_wdl(torch.from_numpy(result.astype(np.float32)).to(device))
    return {
        "human": torch.nn.functional.cross_entropy(policy.float(), torch.from_numpy(move).to(device)),
        "result": -(wdl * torch.log_softmax(value.float(), -1)).sum(-1).mean(),
    }


def total_loss(losses: dict[str, torch.Tensor], args: argparse.Namespace) -> torch.Tensor:
    return (
        losses["final_policy"]
        + losses["prior_policy"]
        + args.value_weight * (losses["final_value"] + losses["prior_value"])
        + args.human_weight * losses["human"]
        + args.result_weight * losses["result"]
        + args.puzzle_weight * losses["puzzle"]
    )


def autocast(args: argparse.Namespace):
    enabled = args.amp and str(args.device).startswith("cuda")
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled)


@torch.no_grad()
def evaluate_samples(model: ThinkNet, samples: Samples, args: argparse.Namespace) -> dict[str, float]:
    """Mean losses and statistics of `model` on held-out samples (by source)."""
    model.eval()
    sums: Counter[str] = Counter()
    stat_parts: dict[str, list[torch.Tensor]] = {}
    for start in range(0, len(samples), args.batch_size):
        idx = np.arange(start, min(start + args.batch_size, len(samples)))
        with autocast(args):
            losses, stats = train_losses(model, to_batch(samples, idx), args.device, branch=args.branch)
        for k, v in losses.items():
            sums[k] += v.item() * len(idx)
        for k, v in stats.items():
            stat_parts.setdefault(k, []).append(v.float().cpu())
    out = {f"val/{k}": v / len(samples) for k, v in sums.items()}
    stats = {k: torch.cat(v) for k, v in stat_parts.items()}
    otb = stats["source"] == OTB
    for k in ("prior_top1", "final_top1", "v_prior", "drift", "z"):
        if otb.any():
            out[f"val/{k}"] = float(stats[k][otb].mean())
    return out


def evaluate_puzzles(model: ThinkNet, args: argparse.Namespace) -> dict[str, float]:
    """Puzzle accuracy of the prior, the thinker and the thinker without its memory."""
    from oxidenet.puzzles import read_puzzles, solve_all
    from oxidenet.uci import Engine, ThinkOptions

    puzzles = [(p.fen, p.moves) for p in read_puzzles(args.eval_puzzles, args.eval_puzzle_limit)]
    out = {}
    for name, memory in (("prior", "prior"), ("thinker", "normal"), ("thinker_nomem", "none")):
        options = ThinkOptions(args.lines, args.line_depth, args.branch, args.wide, memory)
        engine = Engine(model, args.device, moves_left_margin=0, think_options=options)
        solved = []
        for first in range(0, len(puzzles), 256):
            solved += solve_all(engine, puzzles[first : first + 256])
        out[f"puzzles/{name}"] = float(np.mean(solved))
    return out


def load(args: argparse.Namespace) -> tuple[ThinkNet, dict]:
    """The ThinkNet to train and its settings: a LoopNet checkpoint becomes its prior with a new reader,
    a ThinkNet checkpoint continues."""
    ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    if ckpt_args.get("model") == "loopnet":
        model, model_args = thinknet_from_loopnet(
            ckpt_args,
            ckpt["model"],
            reader_layers=args.reader_layers,
            lines=args.lines,
            depth=args.line_depth,
            prior_iterations=args.prior_iterations,
        )
    elif ckpt_args.get("model") == "thinknet":
        model = build_model(ckpt_args)
        model.load_state_dict(ckpt["model"])
        model_args = {
            k: ckpt_args[k]
            for k in ("model", "dim", "heads", "enc_layers", "loop_layers", "reader_layers", "prior_iterations")
        }
        model_args.update(lines=args.lines, line_depth=args.line_depth)
    else:
        raise SystemExit(f"--init-from needs a LoopNet or ThinkNet checkpoint, not {ckpt_args.get('model', 'mlp')!r}")
    return model, model_args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init-from", type=Path, required=True, help="LoopNet (warm start) or ThinkNet checkpoint")
    p.add_argument("--out", type=Path, default=None, help="run directory (default runs/thinknet/<timestamp>)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", action="store_true", help="bfloat16 autocast in training (CUDA)")

    d = p.add_argument_group("roots")
    d.add_argument("--data", type=Path, required=True, help=".oxg games (use data/sample.oxg locally)")
    d.add_argument("--min-elo", type=int, default=2100)
    d.add_argument("--val-fraction", type=float, default=0.02)
    d.add_argument("--min-ply", type=int, default=8, help="roots at least this many plies into their game")
    d.add_argument("--puzzles", type=Path, default=None, help="Lichess-format puzzle CSV for puzzle roots")
    d.add_argument("--puzzle-fraction", type=float, default=0.0, help="share of each generation's roots")
    d.add_argument(
        "--puzzle-limit", type=int, default=200_000, help="puzzles read from --puzzles (its first ones; 0: all)"
    )

    m = p.add_argument_group("model")
    m.add_argument("--lines", type=int, default=4, help="root lines K")
    m.add_argument("--line-depth", type=int, default=4, help="plies per line D")
    m.add_argument("--branch", type=int, default=1, help="opponent replies B at ply 2 (K x B lines)")
    m.add_argument("--wide", action="store_true", help="the reader also sees every legal move's child")
    m.add_argument("--reader-layers", type=int, default=2, help="warm start: reader transformer layers")
    m.add_argument("--prior-iterations", type=int, default=1, help="warm start: the LoopNet's play iterations")

    t = p.add_argument_group("targets and training")
    t.add_argument("--branch-backup", choices=["min", "mean"], default="min")
    t.add_argument("--final-target", choices=["backup", "1ply"], default="backup")
    t.add_argument("--gamma", type=float, default=1.0, help="discount per ply in the backup (1: none)")
    t.add_argument("--tau", type=float, default=0.05, help="policy target softmax(q_backup / tau)")
    t.add_argument("--target-prior", action="store_true", help="policy target prior * exp(q_backup / tau)")
    t.add_argument(
        "--value-target",
        choices=["max", "mean"],
        default="max",
        help="z: max of q_backup, or its mean under the policy target",
    )
    t.add_argument("--freeze-prior", type=int, default=0, help="first generations that train the reader only")
    t.add_argument("--repetition", type=int, default=2, help="a line repeating a position this often is a draw")
    t.add_argument("--generations", type=int, default=20)
    t.add_argument("--roots", type=int, default=4096, help="roots per generation")
    t.add_argument("--train-steps", type=int, default=200, help="optimizer steps per generation")
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--buffer-generations", type=int, default=4)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--value-weight", type=float, default=1.0)
    t.add_argument("--human-weight", type=float, default=0.1, help="anchor: prior on the human move")
    t.add_argument("--result-weight", type=float, default=0.1, help="anchor: prior value on the game result")
    t.add_argument(
        "--anchor-batch",
        type=int,
        default=0,
        help="fresh OTB positions per step for the two anchors (0: the batch's roots)",
    )
    t.add_argument("--no-puzzle-value", action="store_true", help="puzzle roots train the policies, not the values")
    t.add_argument("--puzzle-weight", type=float, default=0.0, help="final policy on the puzzle solution move")
    t.add_argument(
        "--line-grad", action="store_true", help="train the encoder through the line positions too (memory heavy)"
    )

    e = p.add_argument_group("evaluation")
    e.add_argument("--eval-roots", type=int, default=1024, help="held-out OTB roots (val split)")
    e.add_argument("--eval-puzzles", type=Path, default=None, help="puzzle CSV for puzzle accuracy each eval")
    e.add_argument("--eval-puzzle-limit", type=int, default=1000)
    e.add_argument("--eval-every", type=int, default=1, help="generations between evaluations (0: never)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    out = args.out or Path("runs/thinknet") / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    model, model_args = load(args)
    model.to(args.device)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(model_args)
    (out / "args.json").write_text(json.dumps(config, indent=2))
    optimizer = model.getOptimizer(args.lr)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, writing to {out}", flush=True)

    otb = OtbRoots(args.data, min_elo=args.min_elo, split="train", val_fraction=args.val_fraction, min_ply=args.min_ply)
    puzzles = puzzle_roots(args.puzzles, args.puzzle_limit or None) if args.puzzles and args.puzzle_fraction > 0 else []
    val_roots = OtbRoots(
        args.data, min_elo=args.min_elo, split="val", val_fraction=args.val_fraction, min_ply=args.min_ply
    ).sample(args.eval_roots, np.random.default_rng(12345))
    think = dict(
        lines=args.lines,
        depth=args.line_depth,
        branch=args.branch,
        wide=args.wide,
        gamma=args.gamma,
        tau=args.tau,
        branch_backup=args.branch_backup,
        repetition=args.repetition,
        device=args.device,
        target_prior=args.target_prior,
        value_target=args.value_target,
    )

    def evaluate() -> dict[str, float]:
        row = evaluate_samples(model, root_samples(model, val_roots, **think), args)
        if args.eval_puzzles:
            row.update(evaluate_puzzles(model, args))
        return row

    def record(row: dict[str, float]) -> None:
        with open(out / "metrics.jsonl", "a") as f:
            f.write(
                json.dumps({k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}) + "\n"
            )
        print(summary(row), flush=True)

    if args.eval_every:
        record({"generation": 0, **evaluate()})
    buffer = ReplayBuffer(args.buffer_generations)
    anchor_rng = np.random.default_rng([args.seed, 1])  # its own stream: the roots don't depend on --anchor-batch
    for gen in range(1, args.generations + 1):
        t0 = time.time()
        n_puzzle = round(args.roots * args.puzzle_fraction) if puzzles else 0
        roots = otb.sample(args.roots - n_puzzle, rng)
        roots += [puzzles[i] for i in rng.integers(0, len(puzzles), n_puzzle)] if n_puzzle else []
        samples = root_samples(model, roots, **think)
        buffer.add(gen, samples)
        t_think = time.time() - t0

        model.train()
        model.base.requires_grad_(gen > args.freeze_prior)
        sums: Counter[str] = Counter()
        for _ in range(args.train_steps):
            batch = buffer.sample(args.batch_size, rng)
            with autocast(args):
                losses, _ = train_losses(
                    model, batch, args.device, branch=args.branch, line_grad=args.line_grad,
                    final_target=args.final_target, puzzle_value=not args.no_puzzle_value,
                )  # fmt: skip
                if args.anchor_batch and gen > args.freeze_prior:
                    losses.update(anchor_losses(model, otb.positions, args.anchor_batch, anchor_rng, args.device))
                loss = total_loss(losses, args)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            sums.update({k: v.item() for k, v in losses.items()})
            sums["loss"] += loss.item()
        model.eval()
        t_train = time.time() - t0 - t_think

        row: dict[str, float] = {"generation": gen, "roots": len(roots), "buffer": len(buffer)}
        row["train_z"] = float(samples.value.mean())
        row.update({f"train/{k}": v / max(args.train_steps, 1) for k, v in sums.items()})
        if args.eval_every and gen % args.eval_every == 0:
            row.update(evaluate())
        t_total = time.time() - t0
        row.update(time_think=t_think, time_train=t_train, time_eval=t_total - t_think - t_train, time_total=t_total)

        torch.save(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "args": config, "generation": gen},
            out / f"gen-{gen:03d}.pt",
        )
        record(row)


def summary(row: dict[str, float]) -> str:
    parts = [f"gen {row['generation']:3d}"]
    if "train/loss" in row:
        parts.append(
            f"loss {row['train/loss']:.3f} (final p {row['train/final_policy']:.3f} "
            f"v {row['train/final_value']:.3f} human {row['train/human']:.3f})"
        )
    if "val/final_top1" in row:
        parts.append(
            f"val top1 prior {row['val/prior_top1']:.3f} final {row['val/final_top1']:.3f} "
            f"V {row['val/v_prior']:+.3f} drift {row['val/drift']:+.3f}"
        )
    for name in ("prior", "thinker", "thinker_nomem"):
        if f"puzzles/{name}" in row:
            parts.append(f"puzzles {name} {row[f'puzzles/{name}']:.3f}")
    if "time_think" in row:
        parts.append(
            f"think {row['time_think']:.0f}s train {row['time_train']:.0f}s eval {row['time_eval']:.0f}s "
            f"total {row['time_total'] / 60:.1f} min"
        )
    return ", ".join(parts)


if __name__ == "__main__":
    main()
