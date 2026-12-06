"""Train the policy / value network on an .oxg file.

    uv run python -m oxidenet.main --data output/otb.oxg --epochs 10

Each run writes to runs/<timestamp>/ (or --out):
    last.pt / best.pt   checkpoints (model, optimizer, scheduler, progress); best = lowest val total loss
    metrics.csv         one row per log / validation step
    curves.png          loss and accuracy curves, redrawn after every validation
Resume an interrupted run with --resume runs/<timestamp>/last.pt (saved every --save-every steps).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import torch

from oxidenet.data import OxgDataset
from oxidenet.models import MLP
from oxidenet.training import TrainConfig, Trainer, read_run_args


# Settings that define the data split, LR schedule and layer sizes: fixed for the life of a run.
RESUME_LOCKED = ("data", "min_elo", "val_fraction", "batch_size", "seed", "warmup_steps", "hidden", "depth")


def build_parser(*, suppress_defaults: bool = False) -> argparse.ArgumentParser:
    """With `suppress_defaults`, parsing yields only the options actually given."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def default(value: object) -> object:
        return argparse.SUPPRESS if suppress_defaults else value

    p.add_argument("--data", type=Path, default=default(Path("output/otb.oxg")))
    p.add_argument("--out", type=Path, default=default(None), help="run directory (default: runs/<timestamp>)")
    p.add_argument("--epochs", type=int, default=default(10))
    p.add_argument("--batch-size", type=int, default=default(1024))
    p.add_argument("--min-elo", type=int, default=default(1800))
    p.add_argument(
        "--val-fraction", type=float, default=default(0.02), help="fraction of games held out for validation"
    )
    p.add_argument(
        "--val-every", type=int, default=default(0), help="also validate every N steps (0: only at epoch end)"
    )
    p.add_argument("--max-val-batches", type=int, default=default(0), help="cap on validation batches (0: all)")
    p.add_argument("--log-every", type=int, default=default(100), help="steps between training-metric logs")
    p.add_argument("--warmup-steps", type=int, default=default(500))
    p.add_argument("--grad-clip", type=float, default=default(1.0), help="max gradient norm (0: off)")
    p.add_argument(
        "--value-weight",
        type=float,
        default=default(0.5),
        help="weight of the value loss: total loss = policy loss + value_weight * value loss",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=default(0),
        help="DataLoader worker processes preparing training batches in the background (0: in the main process)",
    )
    p.add_argument(
        "--save-every",
        type=int,
        default=default(5000),
        help="also save last.pt every N steps, so an interrupted epoch resumes where it stopped (0: only at epoch end)",
    )
    p.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=default(True),
        help="mixed precision on CUDA (float16 autocast with a gradient scaler); --no-amp trains in float32",
    )
    p.add_argument("--hidden", type=int, default=default(1024), help="width of the MLP's hidden layers")
    p.add_argument("--depth", type=int, default=default(2), help="number of hidden layers in the MLP")
    p.add_argument("--seed", type=int, default=default(0))
    p.add_argument(
        "--resume",
        type=Path,
        default=default(None),
        help="checkpoint to resume from; its run's settings are restored, and options given here override "
        f"them except {', '.join('--' + k.replace('_', '-') for k in RESUME_LOCKED)}",
    )
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parsed options. When resuming, settings come from (lowest to highest priority) the defaults,
    the checkpoint's run, then the options given on the command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resume is None:
        return args

    given = vars(build_parser(suppress_defaults=True).parse_args(argv))
    saved = {k: v for k, v in read_run_args(args.resume).items() if k in vars(args)}
    for key in RESUME_LOCKED:
        if key in given and key in saved and given[key] != saved[key]:
            flag = "--" + key.replace("_", "-")
            parser.error(f"{flag} was {saved[key]} in the run being resumed and can't be changed")
    merged = {**vars(args), **saved, **given}
    # The run directory is where the checkpoint is now, unless redirected.
    merged["out"] = given.get("out")
    return argparse.Namespace(**merged)


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    common = dict(batch_size=args.batch_size, min_elo=args.min_elo, val_fraction=args.val_fraction)
    train_ds = OxgDataset(args.data, split="train", seed=args.seed, **common)
    val_ds = OxgDataset(args.data, split="val", shuffle=False, **common)
    if len(val_ds.positions) == 0:
        print("validation set is empty: raise --val-fraction", file=sys.stderr)
        return 1

    if args.out:
        out = args.out
    elif args.resume:
        out = args.resume.parent
    else:
        out = Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S")

    model = MLP(hidden=args.hidden, depth=args.depth).to(device)
    config = TrainConfig(
        epochs=args.epochs,
        val_every=args.val_every,
        max_val_batches=args.max_val_batches,
        log_every=args.log_every,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        value_weight=args.value_weight,
        num_workers=args.num_workers,
        save_every=args.save_every,
        amp=args.amp,
    )
    trainer = Trainer(
        model, model.getOptimizer(), train_ds, val_ds, out, device, config, run_args=vars(args)
    )
    if args.resume:
        trainer.resume(args.resume)
        settings = ", ".join(f"{k}={v}" for k, v in vars(args).items() if k not in ("resume", "out"))
        p = trainer.progress
        print(
            f"resuming {args.resume} at epoch {p.epoch} batch {p.batch_in_epoch}, step {p.step}: {settings}"
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"device {device} | {n_params / 1e6:.1f}M params | run dir {out}")
    print(
        f"train: {train_ds.positions.num_games} games, {len(train_ds.positions)} positions, "
        f"{trainer.steps_per_epoch} steps/epoch | val: {val_ds.positions.num_games} games, "
        f"{len(val_ds.positions)} positions"
    )

    best = trainer.fit()
    print(f"done: best val loss {best:.4f}, checkpoints and curves in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
