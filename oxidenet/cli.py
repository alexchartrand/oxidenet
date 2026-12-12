"""The command line.

    oxidenet train policy   --config configs/policy/sample.yaml training.epochs=2 model.dim=64
    oxidenet train thinknet --config configs/thinknet/sample.yaml --init-from runs/best.pt
    oxidenet train sandbox  --config configs/sandbox/thinknet.yaml
    oxidenet eval puzzles | legality | ablation | defense <checkpoint> ...
    oxidenet uci <checkpoint>

A training run's options come from a YAML file (--config) and `section.option=value` arguments, which override it.
`oxidenet train <trainer> --print-config` lists them all with their descriptions.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from importlib import import_module
from pathlib import Path

from oxidenet.config import (
    ConfigError,
    PolicyConfig,
    RunConfig,
    SandboxConfig,
    ThinkNetTrainConfig,
    load_config,
    to_yaml,
)

TRAINERS: dict[str, tuple[type[RunConfig], str, str, str]] = {
    "policy": (PolicyConfig, "oxidenet.training.policy", "runs", "an MLP or a LoopNet on recorded games"),
    "thinknet": (
        ThinkNetTrainConfig,
        "oxidenet.training.thinknet",
        "runs/thinknet",
        "a ThinkNet on full chess, from a trained LoopNet or ThinkNet (--init-from)",
    ),
    "sandbox": (SandboxConfig, "oxidenet.sandbox.train", "runs/sandbox", "a tiny network on endgames, by self-play"),
}
"""Per trainer: its config, its module, where its runs go and what it trains."""

EVALUATIONS = {
    "puzzles": ("oxidenet.evaluation.puzzles", "puzzle accuracy"),
    "legality": ("oxidenet.evaluation.legality", "how often the policy without its legal-move mask picks a legal move"),
    "ablation": ("oxidenet.sandbox.ablation", "sandbox ThinkNet: mates found against line depth and memory"),
    "defense": ("oxidenet.sandbox.defense", "sandbox: how well the prior defends"),
}


def train(trainer: str, argv: list[str]) -> int:
    config_class, module, runs, description = TRAINERS[trainer]
    p = argparse.ArgumentParser(
        prog=f"oxidenet train {trainer}",
        description=f"Trains {description}. --print-config lists the options.",
    )
    p.add_argument("overrides", nargs="*", metavar="section.option=value", help="options, over those of --config")
    p.add_argument("--config", type=Path, help="YAML file of options, e.g. in configs/" + trainer)
    p.add_argument("--out", type=Path, help=f"run directory (default: {runs}/<timestamp>; resuming: the checkpoint's)")
    p.add_argument("--device", default="auto", help="cpu, cuda... (default: cuda if there is one)")
    p.add_argument("--print-config", action="store_true", help="print every option with its value, and stop")
    p.add_argument(
        "--init-from", type=Path, help="checkpoint whose weights start a new run; its layer sizes are reused"
    )
    if trainer == "policy":
        p.add_argument(
            "--resume", type=Path, help="last.pt to continue, with its run's options; given ones override them"
        )
    args = p.parse_intermixed_args(argv)
    resume = getattr(args, "resume", None)
    if resume and args.init_from:
        p.error("--resume and --init-from can't be combined")
    if trainer == "thinknet" and not args.init_from and not args.print_config:
        p.error("--init-from is required: a LoopNet (warm start) or ThinkNet checkpoint")

    def saved_config(path: Path | None) -> dict | None:
        if path is None:
            return None
        from oxidenet.checkpoint import read_checkpoint

        return read_checkpoint(path)[1]

    try:
        config = load_config(
            config_class,
            args.config,
            args.overrides,
            resume=saved_config(resume),
            init_from=saved_config(args.init_from),
            fill_required=args.print_config,
        )
    except (ConfigError, OSError) as e:
        p.error(str(e))
    if args.print_config:
        print(to_yaml(config, describe=True), end="")
        return 0

    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    out = args.out or (resume.parent if resume else Path(runs) / datetime.now().strftime("%Y%m%d-%H%M%S"))
    start = {"resume": resume} if resume else {}
    import_module(module).run(config, out=out, device=torch.device(device), init_from=args.init_from, **start)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(
        prog="oxidenet", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = p.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train", help="train a network")
    t.add_argument("what", choices=TRAINERS, help="; ".join(f"{k}: {v[3]}" for k, v in TRAINERS.items()))
    e = commands.add_parser("eval", help="measure a trained network")
    e.add_argument("what", choices=EVALUATIONS, help="; ".join(f"{k}: {v[1]}" for k, v in EVALUATIONS.items()))
    commands.add_parser("uci", help="play against a trained network in a chess GUI", add_help=False)

    # The rest of the line belongs to the command itself, its --help included.
    used = 1 if argv[:1] == ["uci"] else 2
    args = p.parse_args(argv[:used])
    rest = argv[used:]
    if args.command == "train":
        return train(args.what, rest)
    if args.command == "eval":
        return import_module(EVALUATIONS[args.what][0]).main(rest, prog=f"oxidenet eval {args.what}") or 0
    return import_module("oxidenet.engine.uci").main(rest, prog="oxidenet uci")


if __name__ == "__main__":
    sys.exit(main())
