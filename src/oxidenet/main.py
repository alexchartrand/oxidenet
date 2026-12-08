"""Train the policy / value network on an .oxg file.

    uv run python -m oxidenet.main --data output/otb.oxg --epochs 10
    uv run python -m oxidenet.main --model mlp --hidden 1024 --depth 2   # the Phase 1 MLP

--model loopnet (default) is the search-free transformer with looped move refinement (brain.md,
"Phase 2"); --model mlp the fully connected baseline.

Each run writes to runs/<timestamp>/ (or --out):
    last.pt / best.pt   checkpoints (model, optimizer, scheduler, progress); best = lowest val total loss
    metrics.csv         one row per log / validation step
    curves.png          loss and accuracy curves, redrawn after every validation
Resume an interrupted run with --resume runs/<timestamp>/last.pt (saved every --save-every steps).

Mix endgame games (rust/tools/endgame-gen) into training with --endgames output/endgames.oxg: a share
--endgame-fraction of every training batch comes from that file. Validation stays on --data only.
--moves-left-weight (default 0.1, 0 for none) trains a per-move head predicting the plies to mate,
which the engine (oxidenet-uci) uses to pick the fastest mate among its top moves when winning.

Options can also come from a YAML file with --config: one `option: value` per line, named like the
flags without the leading dashes (`batch-size: 256` or `batch_size: 256`), `amp: false` for --no-amp,
`null` to keep the default. Options given on the command line override the file:
    uv run python -m oxidenet.main --config configs/sample.yaml --epochs 2

Fine-tune a trained network in a new run with --init-from runs/<timestamp>/best.pt: only its weights
are loaded (fresh optimizer, LR schedule and progress), its layer sizes are reused, and --data and the
other options can change. New layers keep their own initialization; a tensor that grew along one
dimension (new input planes appended at the end) keeps the old values and zeros for the new part.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml

from oxidenet.data import OxgDataset
from oxidenet.models import build_model
from oxidenet.training import TrainConfig, Trainer, init_weights, read_run_args


# Settings that define the data split, LR schedule and layer sizes: fixed for the life of a run.
# (--iterations isn't locked: the looped block's weights are shared, so it can change between sessions.)
RESUME_LOCKED = (
    "data",
    "endgames",
    "endgame_fraction",
    "min_elo",
    "val_fraction",
    "batch_size",
    "seed",
    "warmup_steps",
    "lr",  # the LR schedule is restored from the checkpoint
    "model",
    "hidden",
    "depth",
    "dim",
    "heads",
    "enc_layers",
    "loop_layers",
    "moves_left_weight",  # > 0 adds the moves-left head
)

# Settings that define the network's layer sizes: taken from the checkpoint by --init-from.
ARCHITECTURE = ("model", "hidden", "depth", "dim", "heads", "enc_layers", "loop_layers")


def build_parser(*, suppress_defaults: bool = False) -> argparse.ArgumentParser:
    """With `suppress_defaults`, parsing yields only the options actually given."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def default(value: object) -> object:
        return argparse.SUPPRESS if suppress_defaults else value

    p.add_argument(
        "--config",
        type=Path,
        default=default(None),
        help="YAML file of options (`batch-size: 256`); options given on the command line override it",
    )
    p.add_argument("--data", type=Path, default=default(Path("output/otb.oxg")))
    p.add_argument(
        "--endgames",
        type=Path,
        default=default(None),
        help="endgame games (.oxg from endgame-gen) mixed into every training batch",
    )
    p.add_argument(
        "--endgame-fraction",
        type=float,
        default=default(0.07),
        help="share of each training batch taken from --endgames",
    )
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
    p.add_argument(
        "--lr",
        type=float,
        default=default(None),
        help="peak learning rate, reached after --warmup-steps then decayed to 0 "
        "(default: the model's, 5e-4 for loopnet and 1e-3 for mlp); lower it when fine-tuning with --init-from",
    )
    p.add_argument("--grad-clip", type=float, default=default(1.0), help="max gradient norm (0: off)")
    p.add_argument(
        "--value-weight",
        type=float,
        default=default(0.5),
        help="weight of the value loss: total loss = policy loss + value_weight * value loss",
    )
    p.add_argument(
        "--moves-left-weight",
        type=float,
        default=default(0.1),
        help="weight of the moves-left loss: a per-move head predicting plies to mate, trained on games "
        "that end in mate, used by the engine to pick the fastest mate among its top moves; 0: no head",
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
    p.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=default(True),
        help="torch.compile the model on CUDA (fuses small kernels, ~1.7x faster LoopNet training; "
        "compiling takes a few minutes at the start); --no-compile runs eagerly",
    )
    p.add_argument("--model", choices=("loopnet", "mlp"), default=default("loopnet"), help="network architecture")
    p.add_argument("--hidden", type=int, default=default(1024), help="mlp: width of the hidden layers")
    p.add_argument("--depth", type=int, default=default(2), help="mlp: number of hidden layers")
    p.add_argument("--dim", type=int, default=default(256), help="loopnet: token width")
    p.add_argument("--heads", type=int, default=default(8), help="loopnet: attention heads")
    p.add_argument("--enc-layers", type=int, default=default(6), help="loopnet: square transformer layers")
    p.add_argument("--loop-layers", type=int, default=default(2), help="loopnet: layers in the looped block")
    p.add_argument(
        "--iterations",
        type=int,
        default=default(4),
        help="loopnet: maximum iterations of the looped block per training batch (each batch draws 1..N)",
    )
    p.add_argument("--seed", type=int, default=default(0))
    p.add_argument(
        "--resume",
        type=Path,
        default=default(None),
        help="checkpoint to resume from; its run's settings are restored, and options given here override "
        f"them except {', '.join('--' + k.replace('_', '-') for k in RESUME_LOCKED)}",
    )
    p.add_argument(
        "--init-from",
        type=Path,
        default=default(None),
        help="checkpoint whose weights start a new run (fine-tuning): its layer sizes are reused, "
        "everything else (data, epochs, LR schedule...) comes from the options given here",
    )
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parsed options. When resuming, settings come from (lowest to highest priority) the defaults,
    the checkpoint's run, then the options given on the command line. With --init-from, only the layer
    sizes come from the checkpoint."""
    parser = build_parser()
    argv = _with_config(parser, sys.argv[1:] if argv is None else list(argv))
    args = parser.parse_args(argv)
    if args.moves_left_weight < 0:
        parser.error(f"--moves-left-weight must be >= 0, not {args.moves_left_weight}")
    if args.lr is not None and args.lr <= 0:
        parser.error(f"--lr must be > 0, not {args.lr}")
    if args.resume is not None and args.init_from is not None:
        parser.error("--resume and --init-from can't be combined")
    if args.init_from is not None:
        return _with_init_architecture(parser, args, argv)
    if args.resume is None:
        return args

    given = vars(build_parser(suppress_defaults=True).parse_args(argv))
    saved = {k: v for k, v in read_run_args(args.resume).items() if k in vars(args)}
    # The weights were loaded when that run started; resuming restores them from the checkpoint itself.
    saved.pop("init_from", None)
    saved.setdefault("model", "mlp")  # runs from before --model were MLPs
    saved.setdefault("moves_left_weight", 0.0)  # runs from before the moves-left head have none
    saved.setdefault("lr", None)  # runs from before --lr used the model's default
    for key in RESUME_LOCKED:
        if key in given and key in saved and given[key] != saved[key]:
            flag = "--" + key.replace("_", "-")
            parser.error(f"{flag} was {saved[key]} in the run being resumed and can't be changed")
    merged = {**vars(args), **saved, **given}
    # The run directory is where the checkpoint is now, unless redirected.
    merged["out"] = given.get("out")
    return argparse.Namespace(**merged)


def _with_config(parser: argparse.ArgumentParser, argv: list[str]) -> list[str]:
    """`argv` with the options of its --config file inserted before it, so options given on the
    command line win and go through the same type checks (and resume locks) as typed ones."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    path = pre.parse_known_args(argv)[0].config
    if path is None:
        return argv
    try:
        config = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError) as e:
        parser.error(f"can't read --config {path}: {e}")
    if not isinstance(config, dict):
        parser.error(f"--config {path} must be a mapping of option: value")

    actions = {a.dest: a for a in parser._actions if a.option_strings}
    tokens: list[str] = []
    for key, value in config.items():
        dest = str(key).removeprefix("--").replace("-", "_")
        action = actions.get(dest)
        if action is None or dest in ("config", "help"):
            parser.error(f"--config {path}: unknown option {key!r}")
        if value is None:
            continue
        flag = "--" + dest.replace("_", "-")
        if isinstance(action, argparse.BooleanOptionalAction):
            if not isinstance(value, bool):
                parser.error(f"--config {path}: {key} must be true or false, not {value!r}")
            tokens.append(flag if value else "--no-" + flag[2:])
        elif isinstance(value, (dict, list)):
            parser.error(f"--config {path}: {key} must be a single value, not {value!r}")
        else:
            tokens += [flag, str(value)]
    return tokens + argv


def _with_init_architecture(
    parser: argparse.ArgumentParser, args: argparse.Namespace, argv: list[str] | None
) -> argparse.Namespace:
    """`args` with the layer sizes of the --init-from checkpoint's run. Giving a different size is an
    error: none of the saved weights would fit."""
    given = vars(build_parser(suppress_defaults=True).parse_args(argv))
    saved = read_run_args(args.init_from)
    saved.setdefault("model", "mlp")  # runs from before --model were MLPs
    for key in ARCHITECTURE:
        if key not in saved:
            continue
        if key in given and given[key] != saved[key]:
            flag = "--" + key.replace("_", "-")
            parser.error(f"{flag} was {saved[key]} in the run of --init-from and can't be changed")
        setattr(args, key, saved[key])
    return args


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    common = dict(batch_size=args.batch_size, min_elo=args.min_elo, val_fraction=args.val_fraction)
    train_ds = OxgDataset(
        args.data,
        split="train",
        seed=args.seed,
        extra=args.endgames,
        extra_fraction=args.endgame_fraction,
        **common,
    )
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

    model = build_model(vars(args))
    if args.init_from:
        report = init_weights(args.init_from, model)
        print(
            f"weights from {args.init_from}: {len(report.loaded)} tensors loaded, "
            f"{len(report.widened)} widened, {len(report.fresh)} new, {len(report.reset)} reset "
            f"(shape changed), {len(report.dropped)} dropped"
        )
        details = {"widened": report.widened, "new": report.fresh, "reset": report.reset, "dropped": report.dropped}
        for label, keys in details.items():
            if keys:
                print(f"  {label}: {', '.join(keys)}")
    model = model.to(device)
    if args.compile and device.type == "cuda":
        # In place, so state_dict keys (checkpoints) stay the same as without compiling. Dynamic
        # shapes: the number of legal-move tokens changes with every batch.
        model.compile(dynamic=True)
    config = TrainConfig(
        epochs=args.epochs,
        val_every=args.val_every,
        max_val_batches=args.max_val_batches,
        log_every=args.log_every,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        value_weight=args.value_weight,
        moves_left_weight=args.moves_left_weight,
        num_workers=args.num_workers,
        save_every=args.save_every,
        amp=args.amp,
    )
    trainer = Trainer(
        model, model.getOptimizer(args.lr), train_ds, val_ds, out, device, config, run_args=vars(args)
    )
    if args.resume:
        trainer.resume(args.resume)
        settings = ", ".join(f"{k}={v}" for k, v in vars(args).items() if k not in ("resume", "out"))
        p = trainer.progress
        print(
            f"resuming {args.resume} at epoch {p.epoch} batch {p.batch_in_epoch}, step {p.step}: {settings}"
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"device {device} | {args.model} | {n_params / 1e6:.1f}M params | run dir {out}")
    print(
        f"train: {train_ds.positions.num_games} games, {len(train_ds.positions)} positions, "
        f"{trainer.steps_per_epoch} steps/epoch | val: {val_ds.positions.num_games} games, "
        f"{len(val_ds.positions)} positions"
    )
    if train_ds.extra_positions is not None:
        print(
            f"endgames: {train_ds.extra_positions.num_games} games, {len(train_ds.extra_positions)} positions "
            f"from {args.endgames}, {train_ds.extra_size} of every {args.batch_size} training positions"
        )

    best = trainer.fit()
    print(f"done: best val loss {best:.4f}, checkpoints and curves in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
