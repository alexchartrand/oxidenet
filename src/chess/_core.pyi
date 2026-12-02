from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

NUM_PLANES: int
STARTING_FEN: str

class Board:
    def __init__(self, fen: str | None = None) -> None: ...
    def fen(self) -> str: ...
    @property
    def turn(self) -> bool:
        """True if white is to move."""
    def bitboard(self, piece: str) -> int:
        """Bitboard for a FEN piece letter, e.g. "P" (white pawns) or "k" (black king)."""
    def occupied(self) -> int: ...
    def piece_at(self, square: int) -> str | None:
        """FEN letter of the piece on square (0 = a1 .. 63 = h8)."""
    def encode(self) -> NDArray[np.uint8]:
        """(12, 8, 8) array indexed [plane, rank, file]; planes are white PNBRQK then black."""
    def copy(self) -> Board: ...
    def __copy__(self) -> Board: ...

def encode_batch(boards: Sequence[Board]) -> NDArray[np.uint8]:
    """(N, 12, 8, 8) uint8 array."""
