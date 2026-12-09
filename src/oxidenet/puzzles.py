"""Puzzle accuracy of a trained network, as in DeepMind's searchless_chess (src/puzzles.py).

    uv run python -m oxidenet.puzzles runs/<model>/<timestamp>/best.pt

Reads Lichess puzzles (output/puzzles.csv: the 10,000 puzzles of searchless_chess, with
PuzzleId, Rating, FEN and Moves columns). FEN is the position before the opponent's move, Moves
starts with that move and then alternates solver and opponent moves. The engine plays every
solver move with the UCI engine's move choice (oxidenet.uci.Engine). A puzzle is solved when every
solver move matches the solution, or when the first move that differs gives checkmate (Lichess
accepts any mate in one).

DeepMind builds the board by replaying the PGN column; here it starts from the FEN, which is
the same position but without the earlier moves, so the repetition plane and the UCI
repetition filter don't see the game's history.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from oxidenet.game import Game
from oxidenet.uci import Engine, load_model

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
    engine.game = Game(fen)
    for i, move in enumerate(moves):
        if i % 2 == 1:
            predicted, _ = engine.think()
            if predicted != move:
                if predicted is None:
                    return False
                engine.game.make_move(predicted)
                return engine.game.is_checkmate()
        engine.game.make_move(move)
    return True


def bucket_label(lo: int, hi: int) -> str:
    if lo == BUCKETS[0][0]:
        return f"<{hi}"
    if hi == BUCKETS[-1][1]:
        return f"{lo}+"
    return f"{lo}-{hi - 1}"


def report(puzzles: list[Puzzle], solved: list[bool]) -> str:
    lines = [f"Solved {sum(solved)}/{len(solved)} = {100 * sum(solved) / len(solved):.1f}%", "", "| Rating | Puzzles | Solved |", "|---|---|---|"]
    for lo, hi in BUCKETS:
        hits = [s for p, s in zip(puzzles, solved) if lo <= p.rating < hi]
        if hits:
            lines.append(f"| {bucket_label(lo, hi)} | {len(hits)} | {100 * sum(hits) / len(hits):.1f}% |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="training checkpoint (best.pt or last.pt)")
    p.add_argument("--puzzles", type=Path, default=Path("output/puzzles.csv"))
    p.add_argument("--limit", type=int, default=None, help="only the first N puzzles")
    p.add_argument("--iterations", type=int, default=None, help="looped networks: refinement iterations (default: as trained)")
    p.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    p.add_argument("--out", type=Path, default=None, help="write puzzle_id,rating,correct per puzzle to this CSV")
    args = p.parse_args(argv)

    torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint)
    if args.iterations is not None and hasattr(model, "iterations"):
        model.iterations = max(0, args.iterations)
    engine = Engine(model)
    puzzles = read_puzzles(args.puzzles, args.limit)

    solved = []
    start = time.monotonic()
    for i, puzzle in enumerate(puzzles, 1):
        solved.append(solve(engine, puzzle.fen, puzzle.moves))
        if i % 1000 == 0:
            print(f"{i}/{len(puzzles)}: {100 * sum(solved) / i:.1f}% ({time.monotonic() - start:.0f}s)", file=sys.stderr)

    if args.out is not None:
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["puzzle_id", "rating", "correct"])
            w.writerows((p.id, p.rating, int(s)) for p, s in zip(puzzles, solved))
    print(report(puzzles, solved))
    return 0


if __name__ == "__main__":
    sys.exit(main())
