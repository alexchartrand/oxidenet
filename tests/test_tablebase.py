import pytest

from oxidenet._core import Game, Tablebase


@pytest.fixture(scope="module")
def tb() -> Tablebase:
    tb = Tablebase()
    tb.build("KQvK")
    return tb


def test_endgames(tb: Tablebase) -> None:
    assert tb.endgames == ["KQvK"]
    assert "KQvK" in repr(tb)


def test_probe_dtm(tb: Tablebase) -> None:
    assert tb.probe_dtm("k7/8/1K6/8/8/8/7Q/8 w - - 0 1") == 1  # Qh8#
    assert tb.probe_dtm("k7/1Q6/1K6/8/8/8/8/8 b - - 0 1") == 0  # checkmated
    assert tb.probe_dtm("k7/8/1Q6/8/8/8/8/7K b - - 0 1") is None  # stalemate
    assert tb.probe_dtm("8/8/8/4k3/8/8/8/2B1K3 w - - 0 1") is None  # insufficient material
    # Colors swapped: black has the queen, so white (to move) gets mated.
    dtm = tb.probe_dtm("K7/8/2k5/8/8/8/7q/8 w - - 0 1")
    assert dtm is not None and dtm <= 0 and dtm % 2 == 0


def test_best_moves(tb: Tablebase) -> None:
    assert tb.best_moves("k7/8/1K6/8/8/8/7Q/8 w - - 0 1") == ["h2h8"]
    assert tb.best_moves("k7/1Q6/1K6/8/8/8/8/8 b - - 0 1") == []
    # Every best move keeps the mate exactly one move shorter.
    fen = "8/8/8/3k4/8/8/7Q/4K3 w - - 0 1"
    dtm = tb.probe_dtm(fen)
    assert dtm is not None and dtm > 0
    for uci in tb.best_moves(fen):
        g = Game(fen)
        g.make_move(uci)
        assert tb.probe_dtm(g.fen()) == -(dtm - 1)


@pytest.mark.parametrize(
    "fen, message",
    [
        ("8/8/8/4k3/8/8/2P5/4K3 w - - 0 1", "pawns"),
        ("8/8/8/4k3/8/8/2R5/4K3 w - - 0 1", "no KRvK table"),
        ("k7/8/1K6/8/8/8/8/Q7 w - - 0 1", "illegal"),
        ("not a fen", "FEN"),
    ],
)
def test_errors(tb: Tablebase, fen: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        tb.probe_dtm(fen)
    with pytest.raises(ValueError, match=message):
        tb.best_moves(fen)


def test_build_and_load_errors(tmp_path) -> None:
    tb = Tablebase()
    for bad in ["KPvK", "KQRBvK", "nonsense"]:
        with pytest.raises(ValueError):
            tb.build(bad)
    assert Tablebase(tmp_path).endgames == []
    with pytest.raises(OSError):
        Tablebase(tmp_path / "missing")
