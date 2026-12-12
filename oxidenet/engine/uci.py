"""UCI front end for a trained policy network, to play against it in a chess GUI.

    uv run oxidenet-uci runs/<timestamp>/best.pt

There is no search: each move is the network's most likely legal move (or one sampled from its
policy when the Temperature option is above 0), except that a mate in one is always played,
moves that stalemate the opponent are avoided, and, when the value head says the side to move is
winning, so are moves that recreate an earlier position of the game. When winning, a network with a
moves-left head (trained with --moves-left-weight) plays, among the moves the policy rates at least
MOVES_LEFT_MARGIN times its top move, the one it expects to mate soonest. The value head's evaluation of the position is
reported as `info score cp` (or `score mate 1`) before each `bestmove`. Point the GUI at the `oxidenet-uci` script in the
virtual environment (.venv/bin/oxidenet-uci) with the checkpoint as its argument.

For a looped network (--model loopnet), the Iterations option (or --iterations) sets how many times
the refinement block runs per move (default PLAY_ITERATIONS = 1): more iterations, more "thinking", slower moves.

A ThinkNet (docs/brain.md, "ThinkNet: thinking on the board") plays its lines on the board before every move
(`thinking.lines.think`) and the move comes from the reader's final policy, its value from the
reader's final value; the filters above apply to them as to any network. Options Lines (K), Depth (D),
Branch (B) and Wide (--lines, --depth, --branch, --wide; default the model's K and D, B = 1, not wide).
--memory none / shuffle are the ablations (the reader without the lines, or with another position's);
--memory prior plays the prior alone, without thinking.
--fresh-reader wraps a LoopNet checkpoint in a ThinkNet with a new reader (`thinknet_from_loopnet`): its
policy is the LoopNet's, its value head untrained.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TextIO

import torch

from oxidenet.checkpoint import load_model
from oxidenet.game import STARTING_FEN
from oxidenet.models import (
    ThinkNet,
)

from .engine import Engine, ThinkOptions

ENGINE_NAME = "OxideNET"
ENGINE_AUTHOR = "Alexandre Chartrand"


def parse_position(tokens: list[str]) -> tuple[str, list[str]]:
    """FEN and moves of a `position` command's arguments: `startpos | fen <fen>` then optionally `moves ...`."""
    moves: list[str] = []
    if "moves" in tokens:
        i = tokens.index("moves")
        tokens, moves = tokens[:i], tokens[i + 1 :]
    if tokens[:1] == ["startpos"]:
        return STARTING_FEN, moves
    if tokens[:1] == ["fen"]:
        return " ".join(tokens[1:]), moves
    raise ValueError(f"bad position command: {' '.join(tokens)}")


def uci_loop(engine: Engine, inp: TextIO = sys.stdin, out: TextIO = sys.stdout) -> None:
    def send(line: str) -> None:
        print(line, file=out, flush=True)

    for line in inp:
        tokens = line.split()
        if not tokens:
            continue
        cmd, args = tokens[0], tokens[1:]
        if cmd == "uci":
            send(f"id name {ENGINE_NAME}")
            send(f"id author {ENGINE_AUTHOR}")
            send("option name Temperature type string default 0")
            if hasattr(engine.model, "iterations"):
                send(f"option name Iterations type spin default {engine.model.iterations} min 0 max 64")
            if isinstance(engine.model, ThinkNet):
                o, m = engine.think_options, engine.model
                send(f"option name Lines type spin default {m.lines if o.lines is None else o.lines} min 0 max 64")
                send(f"option name Depth type spin default {m.depth if o.depth is None else o.depth} min 0 max 64")
                send(f"option name Branch type spin default {o.branch} min 1 max 16")
                send(f"option name Wide type check default {str(o.wide).lower()}")
            send("uciok")
        elif cmd == "isready":
            send("readyok")
        elif cmd == "ucinewgame":
            engine.set_position(STARTING_FEN, [])
        elif cmd == "setoption":
            # setoption name <name> value <value>
            if "value" in args:
                i = args.index("value")
                name, value = " ".join(args[1:i]), " ".join(args[i + 1 :])
                if name.lower() == "temperature":
                    try:
                        engine.temperature = max(0.0, float(value))
                    except ValueError:
                        send(f"info string bad Temperature: {value}")
                elif name.lower() == "iterations" and hasattr(engine.model, "iterations"):
                    try:
                        engine.model.iterations = max(0, int(value))
                    except ValueError:
                        send(f"info string bad Iterations: {value}")
                elif name.lower() in ("lines", "depth", "branch") and isinstance(engine.model, ThinkNet):
                    try:
                        setattr(
                            engine.think_options, name.lower(), max(1 if name.lower() == "branch" else 0, int(value))
                        )
                    except ValueError:
                        send(f"info string bad {name}: {value}")
                elif name.lower() == "wide" and isinstance(engine.model, ThinkNet):
                    engine.think_options.wide = value.lower() == "true"
        elif cmd == "position":
            try:
                engine.set_position(*parse_position(args))
            except ValueError as e:
                send(f"info string {e}")
        elif cmd == "go":
            # Time controls and depth are ignored: the move comes from one forward pass (one think for a
            # ThinkNet).
            move, score = engine.think()
            if move is None:
                send("bestmove 0000")
            else:
                send(f"info depth 1 score {score} pv {move}")
                send(f"bestmove {move}")
        elif cmd == "quit":
            return
        # "stop" and "ponderhit" need nothing (go answers at once); other commands are ignored.


def add_think_arguments(p: argparse.ArgumentParser) -> None:
    """The ThinkNet options shared by the UCI engine and the puzzle evaluation."""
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


def think_options(args: argparse.Namespace) -> ThinkOptions:
    return ThinkOptions(args.lines, args.depth, args.branch, args.wide, args.memory)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="training checkpoint (best.pt or last.pt)")
    p.add_argument("--temperature", type=float, default=0.0, help="sample moves at this temperature (0: best move)")
    p.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--iterations", type=int, default=None, help="looped networks: refinement iterations per move (default: 1)"
    )
    add_think_arguments(p)
    args = p.parse_args(argv)

    torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint, args.device, args.fresh_reader)
    if args.iterations is not None and hasattr(model, "iterations"):
        model.iterations = max(0, args.iterations)
    engine = Engine(model, args.device, temperature=args.temperature, think_options=think_options(args))
    uci_loop(engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())
