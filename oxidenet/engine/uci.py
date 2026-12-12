"""UCI front end for a trained network, to play against it in a chess GUI.

    uv run oxidenet-uci runs/<timestamp>/best.pt

Point the GUI at the `oxidenet-uci` script in the virtual environment (.venv/bin/oxidenet-uci) with the checkpoint
as its argument. `engine.Engine` describes how moves are chosen. The value's evaluation of the position is
reported as `info score cp` (or `score mate 1`) before each `bestmove`.

UCI options, also available on the command line:
- Temperature: above 0, moves are sampled from the policy.
- Iterations, LoopNet: how many times the refinement block runs per move (default 1): more "thinking", slower moves.
- Lines (K), Depth (D), Branch (B) and Wide, ThinkNet: the lines played before every move (default the model's K and
  D, B = 1, not wide).
On the command line only: --memory none / shuffle are the ThinkNet ablations (the reader without the lines, or with
another position's), --memory prior plays the prior alone, without thinking; --fresh-reader wraps a LoopNet checkpoint
in a ThinkNet with a new reader: its policy is the LoopNet's, its value head untrained.
"""

from __future__ import annotations

import argparse
import sys
from typing import TextIO

from oxidenet.game import STARTING_FEN
from oxidenet.models import ThinkNet

from .engine import Engine
from .options import add_engine_arguments, engine_from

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


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    p = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--temperature", type=float, default=0.0, help="sample moves at this temperature (0: best move)")
    add_engine_arguments(p, threads=1)
    args = p.parse_args(argv)
    uci_loop(engine_from(args, temperature=args.temperature))
    return 0


if __name__ == "__main__":
    sys.exit(main())
