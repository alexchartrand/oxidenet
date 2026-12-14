"""scripts/experiments/thinker_stockfish_check.py, without Stockfish (its searches are given)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oxidenet.config import LoopNetConfig, ThinkNetConfig
from oxidenet.engine import Engine, ThinkOptions
from oxidenet.game import Game
from oxidenet.models import build_model

spec = importlib.util.spec_from_file_location(
    "thinker_stockfish_check", Path(__file__).parents[1] / "scripts/experiments/thinker_stockfish_check.py"
)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

FENS = [
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "6k1/p4ppp/8/8/8/8/8/1RR3K1 w - - 0 1",  # mate in one: b1b8 or c1c8
    "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1",
]
PUZZLES = "PuzzleId,Rating,FEN,Moves\np1,1000,6k1/p4ppp/8/8/8/8/8/1RR3K1 b - - 0 1,a7a6 b1b8\n"


def save(path: Path, config) -> Path:
    path.parent.mkdir()
    torch.save({"model": build_model(config).state_dict(), "config": {"model": config.model_dump()}}, path)
    return path


def test_regret_uses_one_reference_per_root() -> None:
    rows = {"a": {"moves": ["x", "x"]}, "b": {"moves": ["y", "x"]}}
    known = {("f", "x"): 0.1, ("f", "y"): 0.4, ("g", "x"): -0.5}
    regret = check.regrets(rows, ["f", "g"], np.array([0.3, -0.2]), known)
    # Root f: move y searched above the root's own value is the reference.
    np.testing.assert_allclose(regret["a"], [0.3, 0.3])
    np.testing.assert_allclose(regret["b"], [0.0, 0.3])


def test_rank_corr_shares_the_rank_of_ties() -> None:
    assert check.rank_corr(np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])) == pytest.approx(1)
    # Ranks 1.5, 1.5, 3 against 1, 2, 3, in either order of the tied roots.
    a = check.rank_corr(np.array([0.0, 0.0, 1.0]), np.array([1.0, 2.0, 3.0]))
    b = check.rank_corr(np.array([0.0, 0.0, 1.0]), np.array([2.0, 1.0, 3.0]))
    assert a == pytest.approx(b) == pytest.approx(np.sqrt(3) / 2)


def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    torch.manual_seed(0)
    sizes = dict(dim=32, heads=4, enc_layers=1, loop_layers=1)
    loopnet = save(tmp_path / "loop/best.pt", LoopNetConfig(**sizes, iterations=1, moves_left=False))
    thinknet = save(tmp_path / "think/gen-010.pt", ThinkNetConfig(**sizes, prior_iterations=1, reader_layers=1))
    roots, puzzles, out = tmp_path / "roots.json", tmp_path / "puzzles.csv", tmp_path / "out.json"
    roots.write_text(json.dumps({"raw": [{"fen": f, "E": e} for f, e in zip(FENS, (0.1, 1.0, 0.0))]}))
    puzzles.write_text(PUZZLES)

    searched = []

    def search(wanted, args):
        searched.append(wanted)
        return dict.fromkeys(wanted, -0.5)

    monkeypatch.setattr(check, "search_moves", search)
    argv = [str(loopnet), str(thinknet), "--roots", str(roots), "--stockfish", "unused", "--puzzles", str(puzzles)]
    check.main([*argv, "--lines", "2", "--depths", "1,2", "--depth", "2", "--batch", "2", "--out", str(out)])

    data = json.loads(out.read_text())
    rows = data["raw"]["rows"]
    think_rows = ["prior", "D=1", "D=2", "B=1", "no memory", "target"]
    assert list(rows) == ["loop/best:prior", "loop/best:target", *(f"think/gen-010:{r}" for r in think_rows)]
    assert searched == [{fm for r in rows.values() for fm in zip(FENS, r["moves"])}]
    for name, row in rows.items():
        assert all(m in Game(f).legal_moves() for f, m in zip(FENS, row["moves"]))
        if not name.endswith("target"):
            assert row["moves"][1] in ("b1b8", "c1c8")
    differences = data["positions"]["differences"]
    for other in ("prior", "no memory", "B=1", "D=1"):
        assert f"think/gen-010:D=2 - think/gen-010:{other}" in differences
    assert set(differences["think/gen-010:D=2 - loop/best:prior"]) == {"all", "balanced"}
    assert "think/gen-010:prior - loop/best:prior" in differences
    assert set(data["puzzles"]["rows"].values()) == {1.0}

    # The moves are the engine's own.
    from oxidenet.checkpoint import load_model

    engine = Engine(load_model(thinknet), moves_left_margin=0, think_options=ThinkOptions(2, 2, 2, True))
    assert [m for m, _ in engine.choose([Game(f) for f in FENS])] == rows["think/gen-010:D=2"]["moves"]
