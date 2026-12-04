import numpy as np
import pytest

from oxidenet.game import NUM_PLANES, POLICY_SIZE, STARTING_FEN, Game, encode_batch


def test_startpos():
    g = Game()
    assert g.fen() == STARTING_FEN
    assert g.turn is True
    assert g.bitboard("P") == 0xFF00
    assert g.occupied().bit_count() == 32
    assert g.piece_at(4) == "K"  # e1
    assert g.piece_at(28) is None  # e4


def test_fen_round_trip():
    fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b Kq - 3 17"
    assert Game(fen).fen() == fen


def test_invalid_fen():
    with pytest.raises(ValueError):
        Game("not a fen")


def test_encode():
    planes = Game().encode()
    assert planes.shape == (NUM_PLANES, 8, 8)
    assert planes.dtype == np.uint8
    assert planes[:12].sum() == 32
    assert planes[0, 1].all()  # our (white) pawns on rank 2
    assert planes[11, 7, 4] == 1  # their (black) king on e8
    assert planes[12:16].all()  # all castling rights
    assert not planes[16:].any()  # no en passant, no repetition


def test_encode_black_to_move_is_mirrored():
    g = Game()
    g.make_move("e2e4")
    flipped = Game("rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq e6 0 1")
    assert np.array_equal(g.encode(), flipped.encode())
    assert sorted(g.legal_move_indices()) == sorted(flipped.legal_move_indices())


def test_legal_mask():
    g = Game("4k3/8/8/8/8/8/6p1/4K2R b - - 0 1")
    mask = g.legal_mask()
    assert mask.shape == (POLICY_SIZE,) and mask.dtype == np.bool_
    assert sorted(np.flatnonzero(mask).tolist()) == sorted(g.legal_move_indices())


def test_encode_batch():
    games = [Game(), Game("4k3/8/8/8/8/8/8/4K3 w - - 0 1")]
    batch = encode_batch(games)
    assert batch.shape == (2, NUM_PLANES, 8, 8)
    assert np.array_equal(batch[0], games[0].encode())
    assert batch[1].sum() == 2  # two kings, no castling rights


def test_copy_is_independent():
    g = Game()
    assert g.copy() == g
    assert g.copy() is not g


def test_make_and_unmake():
    g = Game()
    start_key = g.key
    for m in ["e2e4", "c7c5", "e4e5", "d7d5"]:
        g.make_move(m)
    assert g.moves() == ["e2e4", "c7c5", "e4e5", "d7d5"]
    assert g.ply == 4
    assert g.ep_square == 43  # d6
    assert g.turn
    g.make_move("e5d6")  # en passant
    assert g.piece_at(35) is None  # d5 pawn captured
    assert g.fen() == "rnbqkbnr/pp2pppp/3P4/2p5/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 3"
    while g.unmake_move() is not None:
        pass
    assert g.fen() == STARTING_FEN
    assert g.key == start_key


def test_state_getters():
    g = Game("4k3/8/8/8/8/8/8/4K3 b Kq - 12 40")
    assert g.turn is False
    assert g.castling_rights == 1 | 8
    assert g.ep_square is None
    assert g.halfmove_clock == 12
    assert g.fullmove_number == 40


def test_threefold_repetition():
    g = Game()
    for _ in range(2):
        for m in ["g1f3", "g8f6", "f3g1", "f6g8"]:
            g.make_move(m)
    assert g.is_threefold_repetition()
    assert not g.is_fifty_move_draw()


def test_invalid_moves():
    g = Game("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    for bad in ["", "e2", "e2e9", "e7e8k"]:
        with pytest.raises(ValueError):
            g.make_move(bad)
    with pytest.raises(ValueError):
        g.make_move("a1a2")  # empty from-square
    with pytest.raises(ValueError):
        g.make_move("e1g1")  # castling without a rook
    with pytest.raises(ValueError):
        g.make_move("e1e3")  # not how a king moves
    with pytest.raises(ValueError):
        g.make_move("e8e7")  # opponent's piece
    assert g.ply == 0


def test_illegal_moves_are_rejected():
    g = Game("4r1k1/8/8/8/8/8/4N3/4K3 w - - 0 1")
    with pytest.raises(ValueError, match="illegal"):
        g.make_move("e2c3")  # knight pinned to the king
    with pytest.raises(ValueError, match="invalid"):
        g.make_move("e2c")


def test_legal_moves():
    g = Game()
    moves = g.legal_moves()
    assert len(moves) == 20
    assert "e2e4" in moves and "g1f3" in moves
    g = Game("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1")
    assert {"b7b8q", "b7b8n", "b7b8r", "b7b8b"} <= set(g.legal_moves())


def test_game_end():
    g = Game()
    for m in ["f2f3", "e7e5", "g2g4", "d8h4"]:  # fool's mate
        g.make_move(m)
    assert g.is_check() and g.is_checkmate() and not g.is_stalemate()
    assert g.legal_moves() == []

    g = Game("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert g.is_stalemate() and not g.is_check() and not g.is_checkmate()

    assert Game("4k3/8/8/8/8/8/8/4KN2 w - - 0 1").is_insufficient_material()
    assert not Game().is_insufficient_material()


def test_equality_ignores_history():
    a = Game()
    for m in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        a.make_move(m)
    assert a == Game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 4 3")
