from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from oxidenet.puzzles import read_puzzles, report, solve  # noqa: E402


class FixedEngine:
    """Stands in for uci.Engine: plays the given moves in order."""

    def __init__(self, *moves: str) -> None:
        self.moves = list(moves)
        self.game = None

    def think(self) -> tuple[str | None, str]:
        return self.moves.pop(0), "cp 0"


# Black plays a7a6; white mates on the back rank with Rb1-b8 or Rc1-c8.
FEN = "6k1/p4ppp/8/8/8/8/8/1RR3K1 b - - 0 1"


def test_solved_when_every_move_matches() -> None:
    assert solve(FixedEngine("b1b8"), FEN, ["a7a6", "b1b8"])


def test_another_mate_in_one_counts() -> None:
    assert solve(FixedEngine("c1c8"), FEN, ["a7a6", "b1b8"])


def test_wrong_move_fails() -> None:
    assert not solve(FixedEngine("b1b2"), FEN, ["a7a6", "b1b8"])


def test_later_moves_are_checked() -> None:
    fen = "4k3/8/8/8/8/8/8/4K2R w K - 0 1"
    moves = ["e1f1", "e8d8", "h1h8", "d8c7"]
    assert not solve(FixedEngine("e8d7"), fen, moves)
    assert solve(FixedEngine("e8d8", "d8c7"), fen, moves)
    assert not solve(FixedEngine("e8d8", "d8e7"), fen, moves)


def test_read_and_report(tmp_path: Path) -> None:
    path = tmp_path / "puzzles.csv"
    path.write_text(f"PuzzleId,Rating,PGN,Solution,FEN,Moves\na,900,,,{FEN},a7a6 b1b8\nb,1600,,,{FEN},a7a6 b1b8\n")
    puzzles = read_puzzles(path)
    assert [p.id for p in puzzles] == ["a", "b"] and puzzles[0].moves == ["a7a6", "b1b8"]
    assert len(read_puzzles(path, limit=1)) == 1
    text = report(puzzles, [True, False])
    assert "Solved 1/2 = 50.0%" in text and "| <1000 | 1 | 100.0% |" in text and "| 1500-1749 | 1 | 0.0% |" in text
