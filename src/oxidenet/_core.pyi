from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

NUM_PLANES: int
STARTING_FEN: str

class Game:
    def __init__(self, fen: str | None = None) -> None: ...
    def fen(self) -> str: ...

    # Position state
    @property
    def turn(self) -> bool:
        """True if white is to move."""
    @property
    def castling_rights(self) -> int:
        """4-bit mask: 1 = K, 2 = Q, 4 = k, 8 = q."""
    @property
    def ep_square(self) -> int | None:
        """En passant target square (0 = a1 .. 63 = h8), or None."""
    @property
    def halfmove_clock(self) -> int: ...
    @property
    def fullmove_number(self) -> int: ...
    @property
    def key(self) -> int:
        """Zobrist key of the current position."""
    @property
    def ply(self) -> int:
        """Number of moves played since the game was created."""

    # Moves
    def make_move(self, uci: str) -> None:
        """Plays a legal UCI move ("e2e4", "e7e8q", castling as "e1g1"). Raises ValueError if malformed or illegal."""
    def legal_moves(self) -> list[str]:
        """Legal moves for the side to move, in UCI notation."""
    def unmake_move(self) -> str | None:
        """Takes back the last move and returns it in UCI notation, or None at the start."""
    def moves(self) -> list[str]:
        """Moves played so far in UCI notation, oldest first."""

    # Game end
    def is_check(self) -> bool:
        """True if the side to move is in check."""
    def is_checkmate(self) -> bool: ...
    def is_stalemate(self) -> bool: ...
    def is_insufficient_material(self) -> bool:
        """Neither side has enough material to ever checkmate."""

    # Draws
    def repetition_count(self) -> int: ...
    def is_threefold_repetition(self) -> bool: ...
    def is_fifty_move_draw(self) -> bool: ...

    # Board queries
    def bitboard(self, piece: str) -> int:
        """Bitboard for a FEN piece letter, e.g. "P" (white pawns) or "k" (black king)."""
    def occupied(self) -> int: ...
    def piece_at(self, square: int) -> str | None:
        """FEN letter of the piece on square (0 = a1 .. 63 = h8)."""
    def encode(self) -> NDArray[np.uint8]:
        """(12, 8, 8) array indexed [plane, rank, file]; planes are white PNBRQK then black."""

    def copy(self) -> Game:
        """Copies the game, including its move history."""
    def __copy__(self) -> Game: ...
    def __eq__(self, other: object) -> bool:
        """Same position (board and state), regardless of move history."""

def encode_batch(games: Sequence[Game]) -> NDArray[np.uint8]:
    """(N, 12, 8, 8) uint8 array of the games' current positions."""
