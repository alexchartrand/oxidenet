"""The endgame sandbox's training loop: alternate self-play generation and training, checkpoint and
evaluate against the tablebases after every generation.

From zero, self-play from random endgame positions almost never mates (mostly repetition draws), so
the 1-ply targets are flat and nothing is learned. `selfplay.start_dtm` is a curriculum: generation g starts
from positions at most start_dtm + start_dtm_step * (g - 1) plies from mate. The tablebase only picks
the start positions; every target still comes from self-play.

    uv run oxidenet train sandbox --config configs/sandbox/loopnet.yaml

The options are in `config.sandbox`. Each run writes to runs/sandbox/<timestamp>/ (or --out):
    gen-<n>.pt      checkpoint after generation n (model, optimizer, config)
    config.yaml     the run's options
    metrics.jsonl   one line per generation: self-play stats, losses, tablebase evaluation
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from oxidenet._core import Tablebase
from oxidenet.checkpoint import read_checkpoint
from oxidenet.config import SandboxConfig
from oxidenet.models import Lines, ThinkNet, build_model, value_wdl
from oxidenet.thinking.expand import dense_legal, net_outputs, per_slot
from oxidenet.thinking.samples import ReplayBuffer, make_samples
from oxidenet.training.common import save_config

from .evaluate import (
    lookahead_chooser,
    mate_test,
    policy_chooser,
    thinker_chooser,
    value_metrics,
)
from .positions import random_positions
from .selfplay import play_games


def losses(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device | str,
    *,
    policy_loss: str = "1ply",
    entropy_weight: float = 0.0,
    is_clip: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(policy loss, value cross-entropy against the soft WDL of the scalar targets: win max(t, 0),
    loss max(-t, 0), draw 1 - |t|, whose expected score is t). Averaged over a LoopNet's iterations in
    training mode. Policy loss:
    - "1ply": cross-entropy against the 1-ply targets softmax(q / tau),
    - "pg": actor-critic, -w * A * log pi(move) - entropy_weight * H(pi), with the advantage A scaled by
      its batch std and the importance weight w = min(pi(move) / behavior_prob, is_clip), detached,
      which corrects for moves sampled by an older policy or by the lookahead."""
    slots = batch["slots"].to(device)
    logits, value = net_outputs(model, batch["planes"].to(device).float(), slots)
    if logits.dim() == 2:
        logits, value = logits[None], value[None]
    legal = slots >= 0
    logp = torch.where(legal, torch.log_softmax(logits.float(), dim=-1), 0.0)
    if policy_loss == "1ply":
        p_loss = -(batch["policy"].to(device) * logp).sum(-1).mean()
    elif policy_loss == "pg":
        move = batch["move"].to(device)
        logp_a = logp.gather(-1, move[None, :, None].expand(len(logp), -1, 1)).squeeze(-1)
        adv = batch["advantage"].to(device)
        adv = adv / (adv.std() + 1e-6) if len(adv) > 1 else adv
        w = (logp_a.detach().exp() / batch["behavior_prob"].to(device)).clamp(max=is_clip)
        entropy = -(logp.exp() * logp).sum(-1)
        p_loss = -(w * adv * logp_a).mean() - entropy_weight * entropy.mean()
    else:
        raise ValueError(f"unknown policy loss {policy_loss!r}")

    wdl = value_wdl(batch["value"].to(device))
    v_loss = -(wdl * torch.log_softmax(value.float(), dim=-1)).sum(-1).mean()
    return p_loss, v_loss


def thinker_losses(
    model: ThinkNet,
    batch: dict[str, torch.Tensor],
    device: torch.device | str,
    *,
    final_target: str = "1ply",
    prior_target: str = "final",
    line_grad: bool = True,
    branch: int = 1,
) -> dict[str, torch.Tensor]:
    """ThinkNet's losses, each a cross-entropy: "final_policy" against the 1-ply target, the bigger
    thinker's policy, their average or the lines' backup (`final_target`); "prior_policy" against the reader's final policy,
    detached, or the 1-ply target (`prior_target`); "final_value" and "prior_value" against the soft WDL
    of the value targets (see `losses`)."""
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

    one_ply = batch["policy"].to(device)
    if final_target == "1ply":
        target = one_ply
    elif final_target == "budget":
        target = batch["budget_policy"].to(device)
    elif final_target == "mix":
        target = 0.5 * (one_ply + batch["budget_policy"].to(device))
    elif final_target == "backup":
        target = batch["backup_policy"].to(device)
    else:
        raise ValueError(f"unknown final target {final_target!r}")
    if prior_target == "final":
        p_target = logp_final.detach().exp()
    elif prior_target == "1ply":
        p_target = one_ply
    else:
        raise ValueError(f"unknown prior target {prior_target!r}")

    wdl = value_wdl(batch["value"].to(device))
    return {
        "final_policy": -(target * logp_final).sum(-1).mean(),
        "prior_policy": -(p_target * logp_prior).sum(-1).mean(),
        "final_value": -(wdl * torch.log_softmax(final_v.float(), -1)).sum(-1).mean(),
        "prior_value": -(wdl * torch.log_softmax(prior_v.float(), -1)).sum(-1).mean(),
    }


def selfplay_stats(trajs: list) -> dict[str, float]:
    out: dict[str, float] = {"games": len(trajs), "plies": float(np.mean([len(t.positions) for t in trajs]))}
    results = Counter(t.result for t in trajs)
    for r in ("mate", "draw", "truncated"):
        out[f"sp_{r}"] = results[r] / len(trajs)
    for eg in sorted({t.endgame for t in trajs}):
        games = [t for t in trajs if t.endgame == eg]
        out[f"{eg}/sp_mate"] = sum(t.result == "mate" for t in games) / len(games)
    return out


def run(config: SandboxConfig, *, out: Path, device: torch.device, init_from: Path | None = None) -> None:
    """Trains, from the weights of the checkpoint `init_from` if given, writing everything to `out`."""
    torch.manual_seed(config.training.seed)
    rng = random.Random(config.training.seed)
    np_rng = np.random.default_rng(config.training.seed)
    endgames = config.data.endgames
    save_config(out, config, "oxidenet train sandbox" + (f" --init-from {init_from}" if init_from else ""))
    saved_config = config.model_dump(mode="json")

    tb = Tablebase(str(config.data.tablebases))
    missing = [eg for eg in endgames if eg not in tb.endgames]
    if missing:
        raise SystemExit(f"no tablebase for {missing} in {config.data.tablebases}")

    model = build_model(config.model).to(device)
    thinknet = isinstance(model, ThinkNet)
    if init_from:
        ckpt, saved = read_checkpoint(init_from, device)
        if thinknet and saved["model"]["name"] == "loopnet":
            model.load_base(ckpt["model"])  # warm start: the LoopNet becomes the prior, the reader is new
        else:
            model.load_state_dict(ckpt["model"])
    optimizer = model.make_optimizer(config.training.lr)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, writing to {out}")

    # Fixed evaluation positions (their own seed, so runs with different seeds share them).
    eval_rng = random.Random(12345)
    value_set = [
        (eg, f, d) for eg in endgames for f, d in random_positions(tb, eg, config.evaluation.value_positions, eval_rng)
    ]
    mate_set = [
        (eg, f, d)
        for eg in endgames
        for f, d in random_positions(tb, eg, config.evaluation.mate_positions, eval_rng, attacker_to_move=True)
    ]

    buffer = ReplayBuffer(config.training.buffer_generations)
    for gen in range(1, config.training.generations + 1):
        t0 = time.time()
        max_dtm = (
            config.selfplay.start_dtm + config.selfplay.start_dtm_step * (gen - 1)
            if config.selfplay.start_dtm
            else None
        )
        starts = []
        for _ in range(config.selfplay.games):
            eg = rng.choice(endgames)
            starts.append((eg, random_positions(tb, eg, 1, rng, max_dtm=max_dtm)[0][0]))
        trajs = play_games(
            model,
            starts,
            gamma=config.targets.gamma,
            temperature=config.selfplay.temperature,
            act=config.selfplay.act,
            tau=config.targets.tau,
            repetition=config.thinking.repetition,
            max_plies=config.selfplay.max_plies,
            rng=rng,
            device=device,
            think=(config.model.lines, config.model.line_depth) if thinknet else None,
            budget=(
                config.model.lines * config.targets.budget_scale,
                config.model.line_depth * config.targets.budget_scale,
            )
            if thinknet and config.targets.final_policy in ("budget", "mix")
            else None,
            branch=config.thinking.branch,
            wide=config.thinking.wide,
        )
        samples = make_samples(
            trajs,
            gamma=config.targets.gamma,
            value_target=config.targets.value,
            lam=config.targets.lam,
            nstep=config.targets.nstep,
            tau=config.targets.tau,
            branch_backup=config.targets.branch_backup,
        )
        buffer.add(gen, samples)
        t_play = time.time() - t0

        model.train()
        sums: Counter[str] = Counter()
        for _ in range(config.training.steps):
            batch = buffer.sample(config.training.batch_size, np_rng)
            if thinknet:
                parts = thinker_losses(
                    model,
                    batch,
                    device,
                    final_target=config.targets.final_policy,
                    prior_target=config.targets.prior_policy,
                    line_grad=config.training.line_grad,
                    branch=config.thinking.branch,
                )
                p_loss = parts["final_policy"] + parts["prior_policy"]
                v_loss = parts["final_value"] + parts["prior_value"]
            else:
                p_loss, v_loss = losses(
                    model,
                    batch,
                    device,
                    policy_loss=config.training.policy_loss,
                    entropy_weight=config.training.entropy_weight,
                    is_clip=config.training.is_clip,
                )
                parts = {"policy_loss": p_loss, "value_loss": v_loss}
            loss = p_loss + config.training.value_weight * v_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            sums.update({"policy_loss": p_loss.item(), "value_loss": v_loss.item()})
            if thinknet:
                sums.update({f"loss_{k}": v.item() for k, v in parts.items()})
        model.eval()
        t_train = time.time() - t0 - t_play

        row: dict[str, float] = {
            "generation": gen,
            "max_start_dtm": max_dtm or 0,
            **selfplay_stats(trajs),
            "samples": len(samples),
            "buffer": len(buffer),
        }
        steps = max(config.training.steps, 1)
        row.update({k: v / steps for k, v in sums.items()})
        if config.evaluation.every and gen % config.evaluation.every == 0:
            row.update(value_metrics(model, value_set, config.targets.gamma, device))
            choosers = [
                ("policy", policy_chooser(model, device)),
                ("lookahead", lookahead_chooser(model, config.targets.gamma, config.thinking.repetition, device)),
            ]
            if thinknet:
                choosers += [
                    (
                        name,
                        thinker_chooser(
                            model,
                            config.model.lines,
                            config.model.line_depth,
                            config.thinking.repetition,
                            memory,
                            device,
                            config.thinking.branch,
                            config.thinking.wide,
                        ),
                    )
                    for name, memory in (("thinker", "normal"), ("thinker_nomem", "none"))
                ]
            for name, chooser in choosers:
                result = mate_test(chooser, tb, mate_set, config.evaluation.max_plies, seed=config.training.seed)
                row.update({f"{name}/{k}": v for k, v in result.items()})
        row.update(time_play=t_play, time_train=t_train, time_total=time.time() - t0)

        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": saved_config,
                "generation": gen,
            },
            out / f"gen-{gen:03d}.pt",
        )
        with open(out / "metrics.jsonl", "a") as f:
            f.write(
                json.dumps({k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}) + "\n"
            )
        print(_summary(row), flush=True)


def _summary(row: dict[str, float]) -> str:
    parts = [
        f"gen {row['generation']:3d}",
        f"dtm<={row['max_start_dtm']}" if row["max_start_dtm"] else "dtm any",
        f"plies {row['plies']:5.1f}",
        f"sp mate/draw/trunc {row['sp_mate']:.2f}/{row['sp_draw']:.2f}/{row['sp_truncated']:.2f}",
        f"loss p {row['policy_loss']:.3f} v {row['value_loss']:.3f}",
    ]
    if "value_sign_acc" in row:
        parts.append(
            f"V sign {row['value_sign_acc']:.3f} corr {row['value_corr_win']:.2f}/{row['value_corr_loss']:.2f}"
        )
        for name in ("policy", "lookahead", "thinker", "thinker_nomem"):
            if f"{name}/mate_rate" not in row:
                continue
            excess = row[f"{name}/excess_plies"]
            parts.append(f"{name} mate {row[f'{name}/mate_rate']:.2f} (+{excess:.1f})")
    parts.append(f"{row['time_total']:.0f}s")
    return " | ".join(parts)
