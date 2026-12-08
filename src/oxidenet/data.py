"""Training batches from .oxg game files.

Positions are rebuilt in Rust on demand (replaying each game up to the sampled
ply, in parallel, with the GIL released), so batches are drawn uniformly from
the whole file in shuffled order without holding positions in memory.

    from torch.utils.data import DataLoader
    from oxidenet.data import OxgDataset

    ds = OxgDataset("output/online.oxg", batch_size=1024, min_elo=1800)
    loader = DataLoader(ds, batch_size=None, pin_memory=True)
    for epoch in range(epochs):
        ds.set_epoch(epoch)
        for batch in loader:
            planes = batch["planes"].to(device, non_blocking=True).float()
            legal = batch["legal"].to(device, non_blocking=True)
            logits = model(planes).masked_fill(~legal, float("-inf"))
            loss = F.cross_entropy(logits, batch["policy"].to(device))
            ...
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from oxidenet._core import PositionSet

if TYPE_CHECKING:
    import torch

__all__ = ["Batch", "OxgDataset", "PositionSet", "iter_batches"]


class Batch(NamedTuple):
    planes: NDArray[np.uint8]
    """(N, NUM_PLANES, 8, 8) input planes from the side to move's point of view: our PNBRQK,
    their PNBRQK, castling rights (ours K/Q, theirs K/Q), en passant square, repetition."""
    legal: NDArray[np.bool_]
    """(N, POLICY_SIZE) True at the policy index of every legal move. Mask the logits with it:
    `logits.masked_fill(~legal, float("-inf"))` before the softmax / cross-entropy."""
    turn: NDArray[np.uint8]
    """(N,) 1 if white is to move."""
    policy: NDArray[np.int64]
    """(N,) policy index of the move played, relative to the side to move (see POLICY_SIZE)."""
    value: NDArray[np.int8]
    """(N,) game result for the side to move: 1 win, 0 draw, -1 loss."""
    mover_elo: NDArray[np.uint16]
    """(N,) Elo of the side to move, 0 if unrated."""
    opponent_elo: NDArray[np.uint16]
    """(N,) Elo of the opponent, 0 if unrated."""
    rule50: NDArray[np.uint8]
    """(N,) half-moves since the last capture or pawn move, capped at 255."""
    mate_plies: NDArray[np.uint16]
    """(N,) if the game ends in checkmate, plies left until mate counting the move played
    (1 = this move mates); 0 if it doesn't end in checkmate."""


def iter_batches(
    positions: PositionSet,
    batch_size: int,
    *,
    shuffle: bool = True,
    seed: int = 0,
    drop_last: bool = False,
    shard: int = 0,
    num_shards: int = 1,
    start_batch: int = 0,
) -> Iterator[Batch]:
    """One epoch over every position in `positions`.

    With `shuffle`, the order is a fresh permutation of all positions for each
    `seed`. Batch k goes to shard `k % num_shards`, so DataLoader workers (or
    distributed ranks) given the same seed split one epoch without overlap.
    The first `start_batch` batches of the epoch are skipped without being built
    (to resume an interrupted epoch).
    """
    for _, idx in _iter_indices(len(positions), batch_size, shuffle, seed, drop_last, shard, num_shards, start_batch):
        yield Batch(*positions.get_batch(idx))


def _iter_indices(
    n: int,
    batch_size: int,
    shuffle: bool,
    seed: int,
    drop_last: bool,
    shard: int,
    num_shards: int,
    start_batch: int,
) -> Iterator[tuple[int, NDArray[np.uint64]]]:
    """(k, positions of batch k) for the batches of one epoch that `iter_batches` builds."""
    # The order holds one index per position (every DataLoader worker has its own copy), so keep it
    # as small as possible: uint32 while it fits, shuffled in place, widened to uint64 batch by batch.
    order = np.arange(n, dtype=np.uint32 if n <= 2**32 else np.uint64)
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    end = n - n % batch_size if drop_last else n
    for k, start in enumerate(range(0, end, batch_size)):
        if k >= start_batch and k % num_shards == shard:
            yield k, order[start : start + batch_size].astype(np.uint64)


class _ExtraStream:
    """Batch k of an endless stream of `size` positions from `positions`: the positions are cycled
    in passes of `len(positions) // size` batches, each pass a fresh shuffle of `seed`. Any k can be
    built directly, so workers and resumed epochs pick up the same positions."""

    def __init__(self, positions: PositionSet, size: int, seed: int) -> None:
        self.positions = positions
        self.size = size
        self.seed = seed
        self.per_pass = len(positions) // size
        self._pass = -1
        self._order: NDArray[np.uint32] | None = None

    def batch(self, k: int) -> Batch:
        p, offset = divmod(k, self.per_pass)
        if p != self._pass:
            n = len(self.positions)
            self._order = np.random.default_rng([self.seed, p]).permutation(n).astype(np.uint32)
            self._pass = p
        assert self._order is not None
        idx = self._order[offset * self.size : (offset + 1) * self.size].astype(np.uint64)
        return Batch(*self.positions.get_batch(idx))


def _iterable_dataset_base() -> type:
    try:
        from torch.utils.data import IterableDataset
    except ImportError:  # torch is optional; OxgDataset raises on construction instead.
        return object
    return IterableDataset


class OxgDataset(_iterable_dataset_base()):  # type: ignore[misc]
    """PyTorch IterableDataset yielding whole batches as dicts of tensors.

    For a validation set, open the file twice with the same `val_fraction`,
    once with `split="train"` and once with `split="val"`: whole games are held
    out, so no position of a validation game is ever trained on.

    With `extra` (e.g. endgame games from `endgame-gen`), a share `extra_fraction`
    of every batch comes from that file instead (every game with a result, whatever
    the Elo and split filters): `round(batch_size * extra_fraction)` positions, the
    last ones of each batch. An epoch is still one pass over `path`; the extra file
    is cycled, reshuffled on each pass through it.

    Use it with `DataLoader(ds, batch_size=None)`. Each epoch is a new shuffle
    of every position; call `set_epoch(epoch)` before iterating (as with
    DistributedSampler) so each epoch, and every worker, sees the same order.
    Batching is already parallel in Rust; `num_workers > 0` additionally overlaps
    it with the training step. Don't use `persistent_workers`: workers would keep
    the epoch they started with, so every epoch would replay the same shuffle.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        batch_size: int,
        *,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        min_elo: int = 0,
        require_result: bool = True,
        split: Literal["train", "val"] | None = None,
        val_fraction: float = 0.0,
        extra: str | os.PathLike[str] | None = None,
        extra_fraction: float = 0.0,
    ) -> None:
        import torch  # noqa: F401  # fail early if torch is missing

        super().__init__()
        if not 0.0 <= extra_fraction < 1.0:
            raise ValueError(f"extra_fraction must be in [0, 1), not {extra_fraction}")
        self.path = os.fspath(path)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.min_elo = min_elo
        self.require_result = require_result
        self.split = split
        self.val_fraction = val_fraction
        # At least one extra position per batch when asked for, and at least one main position.
        self.extra_size = 0
        if extra is not None and extra_fraction > 0:
            self.extra_size = min(max(1, round(batch_size * extra_fraction)), batch_size - 1)
        self.extra = os.fspath(extra) if extra is not None and self.extra_size > 0 else None
        self.epoch = 0
        self.start_batch = 0
        self._open()

    @property
    def main_size(self) -> int:
        """Positions per batch from `path`."""
        return self.batch_size - self.extra_size

    def _open(self) -> None:
        self.positions = PositionSet(
            self.path,
            min_elo=self.min_elo,
            require_result=self.require_result,
            split=self.split,
            val_fraction=self.val_fraction,
        )
        self.extra_positions = PositionSet(self.extra) if self.extra else None
        if self.extra_positions is not None and len(self.extra_positions) < self.extra_size:
            raise ValueError(
                f"{self.extra}: {len(self.extra_positions)} positions, fewer than the {self.extra_size} per batch"
            )

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        """Shuffle of `epoch`, skipping its first `start_batch` batches (to resume mid-epoch)."""
        self.epoch = epoch
        self.start_batch = start_batch

    def __len__(self) -> int:
        """Batches per epoch."""
        n = len(self.positions)
        return n // self.main_size if self.drop_last else -(-n // self.main_size)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        import torch
        from torch.utils.data import get_worker_info

        info = get_worker_info()
        shard, num_shards = (info.id, info.num_workers) if info else (0, 1)
        seed = self.seed * 1_000_003 + self.epoch
        indices = _iter_indices(
            len(self.positions),
            self.main_size,
            self.shuffle,
            seed,
            self.drop_last,
            shard,
            num_shards,
            self.start_batch,
        )
        extra = _ExtraStream(self.extra_positions, self.extra_size, seed) if self.extra_positions else None
        for k, idx in indices:
            b = Batch(*self.positions.get_batch(idx))
            if extra is not None:
                b = Batch(*(np.concatenate(pair) for pair in zip(b, extra.batch(k))))
            # torch has no uint16 ops on most backends; widen the Elos.
            yield {
                "planes": torch.from_numpy(b.planes),
                "legal": torch.from_numpy(b.legal),
                "turn": torch.from_numpy(b.turn),
                "policy": torch.from_numpy(b.policy),
                "value": torch.from_numpy(b.value),
                "mover_elo": torch.from_numpy(b.mover_elo.astype(np.int16)),
                "opponent_elo": torch.from_numpy(b.opponent_elo.astype(np.int16)),
                "rule50": torch.from_numpy(b.rule50),
                # uint16 too: at most 65535 plies, so int32 is exact.
                "mate_plies": torch.from_numpy(b.mate_plies.astype(np.int32)),
            }

    # PositionSet holds the whole file in memory and isn't picklable; reopen it
    # in each DataLoader worker instead of copying it.
    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        del state["positions"], state["extra_positions"]
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self._open()
