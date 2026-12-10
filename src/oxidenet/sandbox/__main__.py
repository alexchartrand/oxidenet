"""The endgame sandbox's training loop: alternate self-play generation and training, checkpoint and
evaluate against the tablebases after every generation.

From zero, self-play from random endgame positions almost never mates (mostly repetition draws), so
the 1-ply targets are flat and nothing is learned. --start-dtm is a curriculum: generation g starts
from positions at most start_dtm + start_dtm_step * (g - 1) plies from mate. The tablebase only picks
the start positions; every target still comes from self-play.

    uv run python -m oxidenet.sandbox --generations 20 --games 256

Each run writes to runs/sandbox/<timestamp>/ (or --out):
    gen-<n>.pt      checkpoint after generation n (model, optimizer, settings); `build_model` compatible
    metrics.jsonl   one line per generation: self-play stats, losses, tablebase evaluation
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from oxidenet._core import Tablebase
from oxidenet.models import WIN, DRAW, LOSS, build_model

from .actor import net_outputs, play_games
from .buffer import ReplayBuffer, make_samples
from .evaluate import lookahead_chooser, mate_test, policy_chooser, value_metrics
from .positions import ENDGAMES, random_positions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tablebases", default="output/tablebases", help="directory of *.dtm files")
    p.add_argument("--endgames", default=",".join(ENDGAMES), help="comma-separated, e.g. KRvK,KQvK")
    p.add_argument("--out", type=Path, default=None, help="run directory (default runs/sandbox/<timestamp>)")
    p.add_argument("--init-from", type=Path, default=None, help="start from this checkpoint's weights")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)

    m = p.add_argument_group("model")
    m.add_argument("--model", choices=["mlp", "loopnet"], default="loopnet")
    m.add_argument("--dim", type=int, default=64)
    m.add_argument("--heads", type=int, default=4)
    m.add_argument("--enc-layers", type=int, default=2)
    m.add_argument("--loop-layers", type=int, default=1)
    m.add_argument("--iterations", type=int, default=1)
    m.add_argument("--hidden", type=int, default=256, help="MLP width")
    m.add_argument("--depth", type=int, default=2, help="MLP hidden layers")

    s = p.add_argument_group("self-play")
    s.add_argument("--generations", type=int, default=20)
    s.add_argument("--games", type=int, default=256, help="games per generation, all played in parallel")
    s.add_argument("--gamma", type=float, default=0.97, help="discount per ply")
    s.add_argument("--act", choices=["prior", "lookahead"], default="lookahead", help="distribution moves are sampled from")
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--tau", type=float, default=0.02, help="softmax(q / tau) for the policy target and act=lookahead")
    s.add_argument("--repetition", type=int, default=2, help="a position seen this many times is a draw")
    s.add_argument("--max-plies", type=int, default=100)
    s.add_argument(
        "--start-dtm",
        type=int,
        default=3,
        help="curriculum: start positions at most this many plies from mate in generation 1 (0: no limit)",
    )
    s.add_argument("--start-dtm-step", type=int, default=2, help="curriculum: plies added to the limit per generation")

    t = p.add_argument_group("training")
    t.add_argument("--value-target", choices=["td", "nstep", "max"], default="max")
    t.add_argument("--lam", type=float, default=0.0, help="TD(lambda): 0 = 1-step, 1 = game result")
    t.add_argument("--nstep", type=int, default=4)
    t.add_argument("--buffer-generations", type=int, default=4)
    t.add_argument("--train-steps", type=int, default=200, help="optimizer steps per generation")
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--value-weight", type=float, default=1.0)
    t.add_argument(
        "--policy-loss",
        choices=["1ply", "pg"],
        default="1ply",
        help="1ply: cross-entropy to softmax(q / tau); pg: actor-critic, -A * log pi(move) with A = q(move) - V(s)",
    )
    t.add_argument("--entropy-weight", type=float, default=0.01, help="pg: entropy bonus on the policy")
    t.add_argument(
        "--is-clip", type=float, default=2.0, help="pg: cap on the importance weight pi(move) / behavior prob"
    )

    e = p.add_argument_group("evaluation")
    e.add_argument("--eval-every", type=int, default=1, help="generations between evaluations (0: never)")
    e.add_argument("--eval-value", type=int, default=500, help="value positions per endgame")
    e.add_argument("--eval-mate", type=int, default=50, help="mate-test positions per endgame")
    e.add_argument("--eval-max-plies", type=int, default=200)
    return p.parse_args(argv)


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

    t = batch["value"].to(device)
    wdl = torch.zeros(len(t), 3, device=device)
    wdl[:, WIN], wdl[:, LOSS], wdl[:, DRAW] = t.clamp(min=0), (-t).clamp(min=0), 1 - t.abs()
    v_loss = -(wdl * torch.log_softmax(value.float(), dim=-1)).sum(-1).mean()
    return p_loss, v_loss


def selfplay_stats(trajs: list) -> dict[str, float]:
    out: dict[str, float] = {"games": len(trajs), "plies": float(np.mean([len(t.positions) for t in trajs]))}
    results = Counter(t.result for t in trajs)
    for r in ("mate", "draw", "truncated"):
        out[f"sp_{r}"] = results[r] / len(trajs)
    for eg in sorted({t.endgame for t in trajs}):
        games = [t for t in trajs if t.endgame == eg]
        out[f"{eg}/sp_mate"] = sum(t.result == "mate" for t in games) / len(games)
    return out


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    endgames = args.endgames.split(",")
    out = args.out or Path("runs/sandbox") / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (out / "args.json").write_text(json.dumps(config, indent=2))

    tb = Tablebase(args.tablebases)
    missing = [eg for eg in endgames if eg not in tb.endgames]
    if missing:
        raise SystemExit(f"no tablebase for {missing} in {args.tablebases}")

    model = build_model(config).to(args.device)
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location=args.device, weights_only=False)["model"])
    optimizer = model.getOptimizer(args.lr)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, writing to {out}")

    # Fixed evaluation positions (their own seed, so runs with different seeds share them).
    eval_rng = random.Random(12345)
    value_set = [(eg, f, d) for eg in endgames for f, d in random_positions(tb, eg, args.eval_value, eval_rng)]
    mate_set = [
        (eg, f, d) for eg in endgames for f, d in random_positions(tb, eg, args.eval_mate, eval_rng, attacker_to_move=True)
    ]

    buffer = ReplayBuffer(args.buffer_generations)
    for gen in range(1, args.generations + 1):
        t0 = time.time()
        max_dtm = args.start_dtm + args.start_dtm_step * (gen - 1) if args.start_dtm else None
        starts = []
        for _ in range(args.games):
            eg = rng.choice(endgames)
            starts.append((eg, random_positions(tb, eg, 1, rng, max_dtm=max_dtm)[0][0]))
        trajs = play_games(
            model,
            starts,
            gamma=args.gamma,
            temperature=args.temperature,
            act=args.act,
            tau=args.tau,
            repetition=args.repetition,
            max_plies=args.max_plies,
            rng=rng,
            device=args.device,
        )
        samples = make_samples(
            trajs, gamma=args.gamma, value_target=args.value_target, lam=args.lam, nstep=args.nstep, tau=args.tau
        )
        buffer.add(gen, samples)
        t_play = time.time() - t0

        model.train()
        p_sum = v_sum = 0.0
        for _ in range(args.train_steps):
            p_loss, v_loss = losses(
                model,
                buffer.sample(args.batch_size, np_rng),
                args.device,
                policy_loss=args.policy_loss,
                entropy_weight=args.entropy_weight,
                is_clip=args.is_clip,
            )
            loss = p_loss + args.value_weight * v_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            p_sum, v_sum = p_sum + p_loss.item(), v_sum + v_loss.item()
        model.eval()
        t_train = time.time() - t0 - t_play

        row: dict[str, float] = {"generation": gen, "max_start_dtm": max_dtm or 0, **selfplay_stats(trajs), "samples": len(samples), "buffer": len(buffer)}
        steps = max(args.train_steps, 1)
        row.update(policy_loss=p_sum / steps, value_loss=v_sum / steps)
        if args.eval_every and gen % args.eval_every == 0:
            row.update(value_metrics(model, value_set, args.gamma, args.device))
            for name, chooser in (
                ("policy", policy_chooser(model, args.device)),
                ("lookahead", lookahead_chooser(model, args.gamma, args.repetition, args.device)),
            ):
                result = mate_test(chooser, tb, mate_set, args.eval_max_plies, seed=args.seed)
                row.update({f"{name}/{k}": v for k, v in result.items()})
        row.update(time_play=t_play, time_train=t_train, time_total=time.time() - t0)

        torch.save(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "args": config, "generation": gen},
            out / f"gen-{gen:03d}.pt",
        )
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps({k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}) + "\n")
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
        parts.append(f"V sign {row['value_sign_acc']:.3f} corr {row['value_corr_win']:.2f}/{row['value_corr_loss']:.2f}")
        for name in ("policy", "lookahead"):
            excess = row[f"{name}/excess_plies"]
            parts.append(f"{name} mate {row[f'{name}/mate_rate']:.2f} (+{excess:.1f})")
    parts.append(f"{row['time_total']:.0f}s")
    return " | ".join(parts)


if __name__ == "__main__":
    main()
