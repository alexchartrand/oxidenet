"""The command-line options shared by everything that plays with a checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from oxidenet.checkpoint import load_model

from .engine import MOVES_LEFT_MARGIN, Engine, ThinkOptions


def add_engine_arguments(p: argparse.ArgumentParser, *, threads: int) -> None:
    p.add_argument("checkpoint", type=Path, help="training checkpoint (best.pt or last.pt)")
    p.add_argument("--threads", type=int, default=threads, help="PyTorch CPU threads")
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--iterations", type=int, default=None, help="looped networks: refinement iterations per move (default: 1)"
    )
    t = p.add_argument_group("ThinkNet")
    t.add_argument("--lines", type=int, default=None, help="root lines K (default: the model's)")
    t.add_argument("--depth", type=int, default=None, help="plies per line D (default: the model's)")
    t.add_argument("--branch", type=int, default=1, help="opponent replies B at ply 2 (K x B lines)")
    t.add_argument("--wide", action="store_true", help="the reader also sees every legal move's child")
    t.add_argument(
        "--memory",
        choices=["normal", "none", "shuffle", "prior"],
        default="normal",
        help="ablations: none, shuffle; prior: the prior alone, no thinking",
    )
    t.add_argument(
        "--fresh-reader",
        action="store_true",
        help="wrap a LoopNet checkpoint in a ThinkNet with a new reader (policy identical to the LoopNet's)",
    )


def engine_from(
    args: argparse.Namespace, *, temperature: float = 0.0, moves_left_margin: float = MOVES_LEFT_MARGIN
) -> Engine:
    """The engine that the options of `add_engine_arguments` describe."""
    torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint, args.device, args.fresh_reader)
    if args.iterations is not None and hasattr(model, "iterations"):
        model.iterations = max(0, args.iterations)
    options = ThinkOptions(args.lines, args.depth, args.branch, args.wide, args.memory)
    return Engine(model, args.device, temperature, moves_left_margin, options)
