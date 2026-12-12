"""Puzzle accuracy of a trained network, as in DeepMind's searchless_chess (src/puzzles.py).

    uv run python -m oxidenet.puzzles runs/<model>/<timestamp>/best.pt

Reads Lichess puzzles (data/puzzles.csv: the 10,000 puzzles of searchless_chess, with
PuzzleId, Rating, FEN and Moves columns). FEN is the position before the opponent's move, Moves
starts with that move and then alternates solver and opponent moves. The engine plays every
solver move with the UCI engine's move choice (oxidenet.engine.Engine). A puzzle is solved when every
solver move matches the solution, or when the first move that differs gives checkmate (Lichess
accepts any mate in one).

DeepMind builds the board by replaying the PGN column; here it starts from the FEN, which is
the same position but without the earlier moves, so the repetition plane and the UCI
repetition filter don't see the game's history.

Puzzles are solved `--batch` at a time in lockstep: every puzzle waiting for a solver move gets it
from one batched `Engine.choose` (one think for a ThinkNet, see the ThinkNet options and
`--device cuda`). Ablation of a ThinkNet: `--memory none`. A LoopNet with a new reader
(`--fresh-reader`) must score as the LoopNet with `--moves-left-margin 0` (ThinkNet has no moves-left head).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from oxidenet.checkpoint import load_model
from oxidenet.engine import MOVES_LEFT_MARGIN, Engine
from oxidenet.engine.uci import add_think_arguments, think_options
from oxidenet.game import Game

# Rating buckets for the report: [lo, hi).
BUCKETS = [(0, 1000), (1000, 1250), (1250, 1500), (1500, 1750), (1750, 2000), (2000, 2250), (2250, 2500), (2500, 4000)]


@dataclass
class Puzzle:
    id: str
    rating: int
    fen: str
    moves: list[str]


def read_puzzles(path: Path, limit: int | None = None) -> list[Puzzle]:
    puzzles = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            puzzles.append(Puzzle(row["PuzzleId"], int(row["Rating"]), row["FEN"], row["Moves"].split()))
            if limit is not None and len(puzzles) >= limit:
                break
    return puzzles


def solve(engine: Engine, fen: str, moves: list[str]) -> bool:
    """True if the engine finds every solver move (odd indices of `moves`), or a mate where it differs."""
    return solve_all(engine, [(fen, moves)])[0]


def solve_all(engine: Engine, puzzles: list[tuple[str, list[str]]]) -> list[bool]:
    """`solve` for every (FEN, moves) puzzle, in lockstep: each round, every unfinished puzzle plays the
    opponent's move, then all of them get the engine's solver move from one `engine.choose` call."""
    games = [Game(fen) for fen, _ in puzzles]
    step = [0] * len(puzzles)  # next index in the puzzle's moves
    solved: list[bool | None] = [None] * len(puzzles)
    while True:
        waiting = []
        for i, (_, moves) in enumerate(puzzles):
            if solved[i] is not None:
                continue
            while step[i] < len(moves) and step[i] % 2 == 0:
                games[i].make_move(moves[step[i]])
                step[i] += 1
            if step[i] >= len(moves):
                solved[i] = True
            else:
                waiting.append(i)
        if not waiting:
            return solved  # type: ignore[return-value]
        for i, (predicted, _) in zip(waiting, engine.choose([games[i] for i in waiting])):
            expected = puzzles[i][1][step[i]]
            if predicted == expected:
                games[i].make_move(predicted)
                step[i] += 1
            elif predicted is None:
                solved[i] = False
            else:
                games[i].make_move(predicted)
                solved[i] = games[i].is_checkmate()


def bucket_label(lo: int, hi: int) -> str:
    if lo == BUCKETS[0][0]:
        return f"<{hi}"
    if hi == BUCKETS[-1][1]:
        return f"{lo}+"
    return f"{lo}-{hi - 1}"


def report(puzzles: list[Puzzle], solved: list[bool]) -> str:
    lines = [
        f"Solved {sum(solved)}/{len(solved)} = {100 * sum(solved) / len(solved):.1f}%",
        "",
        "| Rating | Puzzles | Solved |",
        "|---|---|---|",
    ]
    for lo, hi in BUCKETS:
        hits = [s for p, s in zip(puzzles, solved) if lo <= p.rating < hi]
        if hits:
            lines.append(f"| {bucket_label(lo, hi)} | {len(hits)} | {100 * sum(hits) / len(hits):.1f}% |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="training checkpoint (best.pt or last.pt)")
    p.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    p.add_argument("--limit", type=int, default=None, help="only the first N puzzles")
    p.add_argument("--iterations", type=int, default=None, help="looped networks: refinement iterations (default: 1)")
    p.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=256, help="puzzles solved in lockstep")
    p.add_argument(
        "--moves-left-margin",
        type=float,
        default=MOVES_LEFT_MARGIN,
        help="winning: the moves-left head picks among moves within this policy ratio of the top (0: off)",
    )
    p.add_argument("--out", type=Path, default=None, help="write puzzle_id,rating,correct per puzzle to this CSV")
    add_think_arguments(p)
    args = p.parse_args(argv)

    torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint, args.device, args.fresh_reader)
    if args.iterations is not None and hasattr(model, "iterations"):
        model.iterations = max(0, args.iterations)
    engine = Engine(model, args.device, moves_left_margin=args.moves_left_margin, think_options=think_options(args))
    puzzles = read_puzzles(args.puzzles, args.limit)

    solved: list[bool] = []
    start = time.monotonic()
    for first in range(0, len(puzzles), args.batch):
        chunk = puzzles[first : first + args.batch]
        solved += solve_all(engine, [(p.fen, p.moves) for p in chunk])
        print(
            f"{len(solved)}/{len(puzzles)}: {100 * sum(solved) / len(solved):.1f}% ({time.monotonic() - start:.0f}s)",
            file=sys.stderr,
        )

    if args.out is not None:
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["puzzle_id", "rating", "correct"])
            w.writerows((p.id, p.rating, int(s)) for p, s in zip(puzzles, solved))
    print(report(puzzles, solved))
    return 0


if __name__ == "__main__":
    sys.exit(main())
