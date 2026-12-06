import struct
from pathlib import Path

import numpy as np
import pytest

from oxidenet.data import PositionSet, iter_batches
from oxidenet.game import NUM_PLANES, POLICY_SIZE, Game


def _move(frm: int, to: int, flag: int = 0) -> int:
    return frm | to << 6 | flag << 12


# 1. f3 e5 2. g4 Qh4# 0-1 (flag 1 = double push)
FOOLS_MATE = [_move(13, 21), _move(52, 36, 1), _move(14, 30, 1), _move(59, 31)]


def _write_oxg(path: Path, games: list[tuple[list[int], int, int]]) -> None:
    """games: (moves, elo, result) with result 0 unknown, 1 white, 2 black, 3 draw."""
    out = bytearray(b"OXGAMES\0" + struct.pack("<HHI", 1, 0, 0))
    for i, (moves, elo, result) in enumerate(games):
        out += struct.pack("<QHHHBB", i, len(moves), elo, elo, result, 0)
        out += struct.pack(f"<{len(moves)}H", *moves)
    path.write_bytes(bytes(out))


@pytest.fixture
def oxg(tmp_path: Path) -> Path:
    path = tmp_path / "games.oxg"
    _write_oxg(
        path,
        [
            (FOOLS_MATE, 1500, 2),
            ([_move(12, 28, 1)], 1500, 0),  # 1. e4, unknown result
            ([_move(11, 27, 1), _move(51, 35, 1)], 1000, 3),  # 1. d4 d5 draw
        ],
    )
    return path


def test_filters(oxg: Path) -> None:
    assert len(PositionSet(oxg)) == 6
    assert len(PositionSet(oxg, require_result=False)) == 7
    ps = PositionSet(oxg, min_elo=1200)
    assert (len(ps), ps.num_games) == (4, 1)


def test_get_batch_matches_replay(oxg: Path) -> None:
    ps = PositionSet(oxg, min_elo=1200)
    planes, legal, turn, policy, value, mover_elo, opponent_elo, rule50 = ps.get_batch(
        np.array([3, 0], dtype=np.uint64)
    )
    assert legal.shape == (2, POLICY_SIZE) and legal.dtype == np.bool_
    assert legal[np.arange(2), policy].all()  # the move played is always legal
    assert planes.shape == (2, NUM_PLANES, 8, 8) and planes.dtype == np.uint8
    assert turn.tolist() == [0, 1]
    assert value.tolist() == [1, -1]  # black won
    assert mover_elo.tolist() == opponent_elo.tolist() == [1500, 1500]
    assert rule50.tolist() == [0, 0]

    g = Game()
    assert np.array_equal(planes[1], g.encode())
    assert np.array_equal(legal[1], g.legal_mask())
    assert policy[1] == g.legal_move_indices()[g.legal_moves().index("f2f3")]
    for uci in ["f2f3", "e7e5", "g2g4"]:
        g.make_move(uci)
    assert np.array_equal(planes[0], g.encode())
    assert np.array_equal(legal[0], g.legal_mask())
    assert policy[0] == 3 * 64 + 39  # Qd8-h4, mirrored to d1-h5
    assert policy[0] == g.legal_move_indices()[g.legal_moves().index("d8h4")]
    assert all(0 <= i < POLICY_SIZE for i in g.legal_move_indices())


def test_get_batch_out_of_range(oxg: Path) -> None:
    with pytest.raises(IndexError):
        PositionSet(oxg).get_batch(np.array([6], dtype=np.uint64))


def test_iter_batches_covers_epoch_once(oxg: Path) -> None:
    ps = PositionSet(oxg)
    batches = list(iter_batches(ps, 4, seed=1))
    assert [len(b.policy) for b in batches] == [4, 2]
    assert [len(b.policy) for b in iter_batches(ps, 4, drop_last=True)] == [4]

    def keys(bs):
        return sorted(p.tobytes() + bytes([t]) for b in bs for p, t in zip(b.planes, b.turn))

    unshuffled = list(iter_batches(ps, 4, shuffle=False))
    shards = [b for s in range(2) for b in iter_batches(ps, 1, seed=1, shard=s, num_shards=2)]
    assert keys(batches) == keys(unshuffled) == keys(shards)


def test_iter_batches_start_skips_batches(oxg: Path) -> None:
    ps = PositionSet(oxg)
    full = [b.policy.tolist() for b in iter_batches(ps, 1, seed=1)]
    assert [b.policy.tolist() for b in iter_batches(ps, 1, seed=1, start_batch=4)] == full[4:]
    shards = [
        b.policy.tolist() for s in range(2) for b in iter_batches(ps, 1, seed=1, start_batch=3, shard=s, num_shards=2)
    ]
    assert sorted(shards) == sorted(full[3:])


def test_bad_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.oxg"
    bad.write_bytes(b"nope")
    with pytest.raises(OSError):
        PositionSet(bad)


def test_train_val_split_partitions_games(tmp_path: Path) -> None:
    path = tmp_path / "many.oxg"
    _write_oxg(path, [(FOOLS_MATE, 1500, 2)] * 200)
    train = PositionSet(path, split="train", val_fraction=0.25)
    val = PositionSet(path, split="val", val_fraction=0.25)
    assert train.num_games + val.num_games == 200
    assert 30 < val.num_games < 70
    assert len(PositionSet(path, split="train")) == len(PositionSet(path)) == 800
    with pytest.raises(ValueError):
        PositionSet(path, split="test")
    with pytest.raises(ValueError):
        PositionSet(path, split="val", val_fraction=1.5)
