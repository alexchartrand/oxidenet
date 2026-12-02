import numpy as np
import pytest

from chess.board import NUM_PLANES, STARTING_FEN, Board, encode_batch


def test_startpos():
    b = Board()
    assert b.fen() == STARTING_FEN
    assert b.turn is True
    assert b.bitboard("P") == 0xFF00
    assert b.occupied().bit_count() == 32
    assert b.piece_at(4) == "K"  # e1
    assert b.piece_at(28) is None  # e4


def test_fen_round_trip():
    fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b Kq - 3 17"
    assert Board(fen).fen() == fen


def test_invalid_fen():
    with pytest.raises(ValueError):
        Board("not a fen")


def test_encode():
    planes = Board().encode()
    assert planes.shape == (NUM_PLANES, 8, 8)
    assert planes.dtype == np.uint8
    assert planes.sum() == 32
    assert planes[0, 1].all()  # white pawns on rank 2
    assert planes[11, 7, 4] == 1  # black king on e8


def test_encode_batch():
    boards = [Board(), Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")]
    batch = encode_batch(boards)
    assert batch.shape == (2, NUM_PLANES, 8, 8)
    assert np.array_equal(batch[0], boards[0].encode())
    assert batch[1].sum() == 2


def test_copy_is_independent():
    b = Board()
    assert b.copy() == b
    assert b.copy() is not b
