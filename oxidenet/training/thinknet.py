"""ThinkNet on full chess, warm-started from a LoopNet (docs/backlog.md, "Step 3: warm start on full games").

    uv run oxidenet train thinknet --config configs/thinknet/phase2b.yaml --init-from runs/best.pt

The options are in `config.thinknet`. No games are played. Each generation:

1. Root positions: human positions from the .oxg file (train split, replayed from the game's start so that
   repetitions see the history) and a share `data.puzzle_fraction` of Lichess puzzle positions where the solver is
   to move.
2. With the current network: every legal move's child (the 1-ply q, and the children the reader sees with
   `thinking.wide`), then K lines of D plies from each root, split on the opponent's top-B replies at ply 2
   (`thinking.lines.play_lines`).
3. Targets (`thinking.samples.make_samples`, value target "backup"): q_backup per root move, the lines' ends combined
   over the branches by `targets.branch_backup`, the 1-ply q for moves without lines; policy target
   softmax(q_backup / tau), or prior * exp(q_backup / tau) with `targets.keep_prior`; value target z = max q_backup, or
   its mean under the policy target. Into a replay buffer of the last `training.buffer_generations`.
4. Training (`train_losses`): the reader's final policy toward the backup target, the prior distilled from the final
   policy (detached), both values toward z. Anchors against drift: cross-entropy of the prior on the human move and of
   the prior value on the game result, on the batch's game roots, or with `training.anchor_batch` on that many fresh
   positions per step (they need no lines; a few thousand reused roots are memorised); cross-entropy of the final policy
   on the puzzle solution move (`training.puzzle_weight`, 0 by default). Auxiliary: the reader's q per move toward
   q_backup (`training.q_weight`, 0 by default), which only reading the lines and the children can give. During the first `training.freeze_prior`
   generations only the reader trains (the LoopNet's weights, so the prior and the targets' values, stay fixed).

5. Evaluation, also before training (generation 0), on fixed held-out roots: the losses, top-1 agreement with the human
   move (prior and final), the drift of the targets, mean z - V_prior, and the mean V_prior itself (inflation: it should
   stay put); with `evaluation.puzzles`, puzzle accuracy of the prior and of the thinker (with and without its memory).

The run directory gets config.yaml, metrics.jsonl (a line per generation), last.pt (overwritten every generation, with the
optimizer's state) and the weights alone in gen-<n>.pt every `training.save_every` generations.

The backup target's argmax is a training target only: at play time the reader picks the move.
"""

from __future__ import annotations

import math
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from oxidenet.checkpoint import read_checkpoint, run_config
from oxidenet.config import ThinkNetTrainConfig
from oxidenet.data import PositionSet
from oxidenet.engine import Engine, ThinkOptions
from oxidenet.evaluation.puzzles import read_puzzles, solve_all
from oxidenet.game import Game
from oxidenet.models import (
    ThinkNet,
    build_model,
    expected_score,
    thinknet_from_loopnet,
    value_wdl,
)
from oxidenet.thinking.expand import expand, legal_slots, run_net
from oxidenet.thinking.lines import children, play_lines
from oxidenet.thinking.samples import Position, ReplayBuffer, Samples, Trajectory, make_samples, to_batch
from oxidenet.training.common import log_metrics, optimizer_step, read_batch, save_config, save_generation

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
    amp: bool = False,
) -> Samples:
    """The training samples of `roots`: their lines played by `model` and the backup targets (the policy
    target keeps the prior with `target_prior`; z the "max" of q_backup or its "mean" under that target).
    With `amp` on CUDA the network runs in bfloat16 (the board work is a few percent of the time: the
    network calls are the rest)."""
    model.eval()
    parts = []
    for start in range(0, len(roots), chunk):
        batch = roots[start : start + chunk]
        games = [r.game for r in batch]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and str(device).startswith("cuda")):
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


def q_loss(q: torch.Tensor, target: torch.Tensor, legal: torch.Tensor, lined: torch.Tensor) -> torch.Tensor:
    """Squared error of the reader's q per move, averaged over the roots. In each root the moves with lines count as
    much as all the others together: the others' target is the child value on their own token, nothing to read."""
    error = (q - target).square()
    groups = [legal & lined, legal & ~lined]
    per_root = sum((error * g).sum(1) / g.sum(1).clamp(min=1) for g in groups)
    return (per_root / sum(g.any(1).float() for g in groups).clamp(min=1)).mean()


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
    puzzle roots (0 when the batch has none), and "q" (`q_loss`, every root). Statistics (per root): prior_top1 /
    final_top1, the labelled move is the top move; changed, the final top move isn't the prior's; v_prior; drift,
    z - V_prior; z."""
    read = read_batch(model, batch, device, branch=branch, line_grad=line_grad)
    legal, logp_prior, logp_final = read.legal, read.logp_prior, read.logp_final
    target = batch["backup_policy" if final_target == "backup" else "policy"].to(device)
    z = batch["value"].to(device)
    wdl = value_wdl(z)
    move = batch["move"].to(device)
    source = batch["source"].to(device)
    otb, puzzle = source == OTB, source == PUZZLE
    valued = torch.ones_like(otb) if puzzle_value else otb
    slots, line_move = batch["slots"].to(device), batch["line_move"].to(device)
    lined = (slots[:, :, None] == line_move[:, None, :]).any(-1)

    def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (x * mask).sum() / mask.sum().clamp(min=1)

    log_prior_v = torch.log_softmax(read.prior_value.float(), -1)
    result_wdl = value_wdl(batch["result"].to(device))
    losses = {
        "final_policy": -(target * logp_final).sum(-1).mean(),
        "prior_policy": -(logp_final.detach().exp() * logp_prior).sum(-1).mean(),
        "final_value": masked_mean(-(wdl * torch.log_softmax(read.final_value.float(), -1)).sum(-1), valued),
        "prior_value": masked_mean(-(wdl * log_prior_v).sum(-1), valued),
        "human": masked_mean(-logp_prior.gather(1, move[:, None]).squeeze(1), otb),
        "result": masked_mean(-(result_wdl * log_prior_v).sum(-1), otb),
        "puzzle": masked_mean(-logp_final.gather(1, move[:, None]).squeeze(1), puzzle),
        "q": q_loss(read.q, batch["backup_q"].to(device), legal, lined),
    }
    with torch.no_grad():
        # Top move among the legal ones (the padding's log-probabilities are 0, above every legal one).
        prior_top, final_top = (p.masked_fill(~legal, -math.inf).argmax(-1) for p in (logp_prior, logp_final))
        stats = {
            "prior_top1": (prior_top == move).float(),
            "final_top1": (final_top == move).float(),
            "changed": (final_top != prior_top).float(),
            "v_prior": expected_score(read.prior_value.float()),
            "drift": z - expected_score(read.prior_value.float()),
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


def total_loss(losses: dict[str, torch.Tensor], config: ThinkNetTrainConfig) -> torch.Tensor:
    return (
        losses["final_policy"]
        + losses["prior_policy"]
        + config.training.value_weight * (losses["final_value"] + losses["prior_value"])
        + config.training.human_weight * losses["human"]
        + config.training.result_weight * losses["result"]
        + config.training.puzzle_weight * losses["puzzle"]
        + config.training.q_weight * losses["q"]
    )


def autocast(config: ThinkNetTrainConfig, device: torch.device | str):
    enabled = config.training.amp and str(device).startswith("cuda")
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled)


@torch.no_grad()
def evaluate_samples(
    model: ThinkNet, samples: Samples, config: ThinkNetTrainConfig, device: torch.device | str
) -> dict[str, float]:
    """Mean losses and statistics of `model` on held-out samples (by source)."""
    model.eval()
    sums: Counter[str] = Counter()
    stat_parts: dict[str, list[torch.Tensor]] = {}
    for start in range(0, len(samples), config.training.batch_size):
        idx = np.arange(start, min(start + config.training.batch_size, len(samples)))
        with autocast(config, device):
            losses, stats = train_losses(model, to_batch(samples, idx), device, branch=config.thinking.branch)
        for k, v in losses.items():
            sums[k] += v.item() * len(idx)
        for k, v in stats.items():
            stat_parts.setdefault(k, []).append(v.float().cpu())
    out = {f"val/{k}": v / len(samples) for k, v in sums.items()}
    stats = {k: torch.cat(v) for k, v in stat_parts.items()}
    otb = stats["source"] == OTB
    for k in ("prior_top1", "final_top1", "changed", "v_prior", "drift", "z"):
        if otb.any():
            out[f"val/{k}"] = float(stats[k][otb].mean())
    return out


def evaluate_puzzles(model: ThinkNet, config: ThinkNetTrainConfig, device: torch.device | str) -> dict[str, float]:
    """Puzzle accuracy of the prior, the thinker and the thinker without its memory."""
    puzzles = [(p.fen, p.moves) for p in read_puzzles(config.evaluation.puzzles, config.evaluation.puzzle_limit)]
    out = {}
    for name, memory in (("prior", "prior"), ("thinker", "normal"), ("thinker_nomem", "none")):
        options = ThinkOptions(
            config.model.lines, config.model.line_depth, config.thinking.branch, config.thinking.wide, memory
        )
        engine = Engine(model, device, moves_left_margin=0, think_options=options)
        solved = []
        for first in range(0, len(puzzles), 256):
            solved += solve_all(engine, puzzles[first : first + 256])
        out[f"puzzles/{name}"] = float(np.mean(solved))
    return out


def load(config: ThinkNetTrainConfig, ckpt: dict) -> ThinkNet:
    """The network to train: a LoopNet checkpoint becomes the prior of a ThinkNet with a new reader, a ThinkNet
    checkpoint continues."""
    if run_config(ckpt)["model"]["name"] == "loopnet":
        return thinknet_from_loopnet(config.model, ckpt["model"])
    model = build_model(config.model)
    model.load_state_dict(ckpt["model"])
    return model


def run(config: ThinkNetTrainConfig, *, out: Path, device: torch.device, init_from: Path) -> None:
    """Trains from the checkpoint `init_from` (`load`), writing everything to `out`."""
    torch.manual_seed(config.training.seed)
    rng = np.random.default_rng(config.training.seed)
    random.seed(config.training.seed)
    ckpt, _ = read_checkpoint(init_from)
    model = load(config, ckpt).to(device)
    if config.training.compile and device.type == "cuda":
        model.compile_layers()
    save_config(out, config, f"oxidenet train thinknet --init-from {init_from}")
    optimizer = model.make_optimizer(config.training.lr)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, writing to {out}", flush=True)

    otb = OtbRoots(
        config.data.path,
        min_elo=config.data.min_elo,
        split="train",
        val_fraction=config.data.val_fraction,
        min_ply=config.data.min_ply,
    )
    puzzles = (
        puzzle_roots(config.data.puzzles, config.data.puzzle_limit or None)
        if config.data.puzzles and config.data.puzzle_fraction > 0
        else []
    )
    val_roots = OtbRoots(
        config.data.path,
        min_elo=config.data.min_elo,
        split="val",
        val_fraction=config.data.val_fraction,
        min_ply=config.data.min_ply,
    ).sample(config.evaluation.roots, np.random.default_rng(12345))
    think = dict(
        lines=config.model.lines,
        depth=config.model.line_depth,
        branch=config.thinking.branch,
        wide=config.thinking.wide,
        gamma=config.targets.gamma,
        tau=config.targets.tau,
        branch_backup=config.targets.branch_backup,
        repetition=config.thinking.repetition,
        device=device,
        target_prior=config.targets.keep_prior,
        value_target=config.targets.value,
        amp=config.training.amp,
    )

    def evaluate() -> dict[str, float]:
        row = evaluate_samples(model, root_samples(model, val_roots, **think), config, device)
        if config.evaluation.puzzles:
            row.update(evaluate_puzzles(model, config, device))
        return row

    def record(row: dict[str, float]) -> None:
        log_metrics(out, row)
        print(summary(row), flush=True)

    if config.evaluation.every:
        record({"generation": 0, **evaluate()})
    buffer = ReplayBuffer(config.training.buffer_generations)
    anchor_rng = np.random.default_rng(
        [config.training.seed, 1]
    )  # its own stream: the roots don't depend on anchor_batch
    for gen in range(1, config.training.generations + 1):
        t0 = time.time()
        n_puzzle = round(config.training.roots * config.data.puzzle_fraction) if puzzles else 0
        roots = otb.sample(config.training.roots - n_puzzle, rng)
        roots += [puzzles[i] for i in rng.integers(0, len(puzzles), n_puzzle)] if n_puzzle else []
        samples = root_samples(model, roots, **think)
        buffer.add(gen, samples)
        t_think = time.time() - t0

        model.train()
        model.base.requires_grad_(gen > config.training.freeze_prior)
        sums: Counter[str] = Counter()
        for _ in range(config.training.steps):
            batch = buffer.sample(config.training.batch_size, rng)
            with autocast(config, device):
                losses, _ = train_losses(
                    model, batch, device, branch=config.thinking.branch, line_grad=config.training.line_grad,
                    final_target=config.targets.final_policy, puzzle_value=config.training.puzzle_value,
                )  # fmt: skip
                if config.training.anchor_batch and gen > config.training.freeze_prior:
                    losses.update(anchor_losses(model, otb.positions, config.training.anchor_batch, anchor_rng, device))
                loss = total_loss(losses, config)
            optimizer_step(model, optimizer, loss)
            sums.update({k: v.item() for k, v in losses.items()})
            sums["loss"] += loss.item()
        model.eval()
        t_train = time.time() - t0 - t_think

        row: dict[str, float] = {"generation": gen, "roots": len(roots), "buffer": len(buffer)}
        row["train_z"] = float(samples.value.mean())
        row.update({f"train/{k}": v / max(config.training.steps, 1) for k, v in sums.items()})
        if config.evaluation.every and gen % config.evaluation.every == 0:
            row.update(evaluate())
        t_total = time.time() - t0
        row.update(time_think=t_think, time_train=t_train, time_eval=t_total - t_think - t_train, time_total=t_total)

        save_generation(
            out, model, optimizer, config, gen,
            every=config.training.save_every, last=gen == config.training.generations,
        )  # fmt: skip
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
