from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from oxidenet.evaluation.puzzles import read_puzzles, report, solve


class FixedEngine:
    """Stands in for uci.Engine: plays the given moves in order."""

    def __init__(self, *moves: str) -> None:
        self.moves = list(moves)
        self.game = None

    def choose(self, games: list) -> list[tuple[str | None, str]]:
        return [(self.moves.pop(0), "cp 0") for _ in games]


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


def test_lockstep_batch_matches_one_at_a_time() -> None:
    from oxidenet.engine import Engine
    from oxidenet.evaluation.puzzles import solve_all
    from oxidenet.models import LoopNet

    torch.manual_seed(0)
    engine = Engine(LoopNet(dim=32, heads=4, enc_layers=1, loop_layers=1, iterations=1).eval())
    puzzles = [
        ("4r1k1/2p1qpp1/3p4/1p1P2PQ/1P5b/3R3P/2PBr3/5RK1 b - - 6 26", ["h4f2", "f1f2", "e2f2", "g1f2"]),
        ("r5k1/1pp2Bp1/5n1p/1q2N3/3P4/7P/5PP1/4Q1K1 b - - 2 30", ["g8f8", "f7c4", "b5c4", "e5c4"]),
        ("3r1rk1/Q3qppp/8/1ppb4/2Pn1B1n/2N3P1/PP3P2/R2R1K2 w - - 0 21", ["a7e7", "d5g2", "f1e1", "h4f3"]),
        ("8/p5k1/1pp2pp1/4Pp1p/5P1P/2P3P1/PP4K1/8 b - - 0 35", ["f6e5", "f4e5", "g7f7", "g2f3", "f7e6", "f3f4"]),
        (FEN, ["a7a6", "b1b8"]),
    ]
    assert solve_all(engine, puzzles) == [solve(engine, f, m) for f, m in puzzles]
