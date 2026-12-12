"""Usage: uv run python scripts/build_puzzle_set.py <lichess_db_puzzle.csv[.zst]> <out_dir> [options]

The puzzle training set for ThinkNet (docs/backlog.md, step 3): Lichess's puzzle database (CC0,
https://database.lichess.org/lichess_db_puzzle.csv.zst) without DeepMind's 10k evaluation puzzles
(data/puzzles.csv, removed by PuzzleId and by FEN), shuffled, split into

    <out_dir>/puzzles-train.csv     the rest
    <out_dir>/puzzles-heldout.csv   --heldout puzzles, for validation during training

in the evaluation set's columns (PuzzleId, Rating, FEN, Moves, Themes), readable by
`oxidenet.evaluation.puzzles.read_puzzles` and `oxidenet train thinknet` (data.puzzles). Only puzzles with a rating deviation
of at most --max-rating-deviation and at least --min-plays plays are kept.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import sys
from collections.abc import Iterator
from pathlib import Path

COLUMNS = ["PuzzleId", "Rating", "FEN", "Moves", "Themes"]


def open_text(path: Path) -> io.TextIOBase:
    if path.suffix == ".zst":
        from compression import zstd

        return zstd.open(path, "rt", newline="")
    return open(path, newline="")


def lichess_rows(path: Path) -> Iterator[dict[str, str]]:
    with open_text(path) as f:
        yield from csv.DictReader(f)


def build(
    source: Path,
    exclude: Path,
    out_dir: Path,
    *,
    heldout: int,
    max_rating_deviation: int,
    min_plays: int,
    seed: int,
) -> dict[str, int]:
    with open(exclude, newline="") as f:
        excluded = list(csv.DictReader(f))
    ids = {r["PuzzleId"] for r in excluded}
    fens = {r["FEN"] for r in excluded}

    counts = {"read": 0, "excluded": 0, "filtered": 0}
    kept = []
    for row in lichess_rows(source):
        counts["read"] += 1
        if row["PuzzleId"] in ids or row["FEN"] in fens:
            counts["excluded"] += 1
        elif int(row["RatingDeviation"]) > max_rating_deviation or int(row["NbPlays"]) < min_plays:
            counts["filtered"] += 1
        else:
            kept.append([row[c] for c in COLUMNS])
    random.Random(seed).shuffle(kept)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("puzzles-heldout.csv", kept[:heldout]), ("puzzles-train.csv", kept[heldout:])):
        with open(out_dir / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            w.writerows(rows)
    counts["heldout"] = min(heldout, len(kept))
    counts["train"] = max(len(kept) - heldout, 0)
    return counts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", type=Path, help="lichess_db_puzzle.csv or .csv.zst")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--exclude", type=Path, default=Path("data/puzzles.csv"), help="the evaluation puzzles")
    p.add_argument("--heldout", type=int, default=5000)
    p.add_argument("--max-rating-deviation", type=int, default=100)
    p.add_argument("--min-plays", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    counts = build(
        args.source,
        args.exclude,
        args.out_dir,
        heldout=args.heldout,
        max_rating_deviation=args.max_rating_deviation,
        min_plays=args.min_plays,
        seed=args.seed,
    )
    print(" ".join(f"{k} {v}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
