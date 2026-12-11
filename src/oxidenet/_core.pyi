import os
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

NUM_PLANES: int
"""Input planes: our PNBRQK, their PNBRQK, castling (ours K/Q, theirs K/Q), en passant, repetition."""
POLICY_SIZE: int
"""Size of the policy head: from * 64 + to (queen promotions included), then 72 under-promotion slots.
Squares are relative to the side to move (mirrored for black)."""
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
    def legal_move_indices(self) -> list[int]:
        """Policy index of each legal move (relative to the side to move), aligned with legal_moves().
        For masking the policy output; the move for an index is the legal_moves() entry at the same position."""
    def legal_mask(self) -> NDArray[np.bool_]:
        """(POLICY_SIZE,) True at the policy index of every legal move. Set the other logits to -inf."""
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
        """(NUM_PLANES, 8, 8) array indexed [plane, rank, file], from the side to move's point of view
        (ranks mirrored and colors swapped when black is to move)."""

    def copy(self) -> Game:
        """Copies the game, including its move history."""
    def __copy__(self) -> Game: ...
    def __eq__(self, other: object) -> bool:
        """Same position (board and state), regardless of move history."""

def encode_batch(games: Sequence[Game]) -> NDArray[np.uint8]:
    """(N, NUM_PLANES, 8, 8) uint8 array of the games' current positions (see Game.encode)."""

class PositionSet:
    """Every position of the kept games in an .oxg file, numbered 0..len()-1."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        min_elo: int = 0,
        require_result: bool = True,
        split: Literal["train", "val"] | None = None,
        val_fraction: float = 0.0,
    ) -> None:
        """min_elo: both players rated at least this. require_result: skip games with unknown result.
        split: keep only the "train" or "val" games, a fraction val_fraction of the games being held out
        for validation (assigned by a hash of the game id, so the split is stable and never cuts a game)."""
    def __len__(self) -> int: ...
    @property
    def num_games(self) -> int: ...
    def games(self, positions: Sequence[int]) -> list[tuple[Game, str]]:
        """The games at `positions`, replayed from their start (repetitions see the history), with the
        move played there (UCI)."""
    def get_batch(
        self, positions: NDArray[np.uint64]
    ) -> tuple[
        NDArray[np.uint8],
        NDArray[np.bool_],
        NDArray[np.uint8],
        NDArray[np.int64],
        NDArray[np.int8],
        NDArray[np.uint16],
        NDArray[np.uint16],
        NDArray[np.uint8],
        NDArray[np.uint16],
    ]:
        """(planes (N,NUM_PLANES,8,8) uint8, legal (N,POLICY_SIZE) bool mask, turn (N,) uint8 1=white, policy (N,) int64, value (N,) int8
        for side to move, mover_elo (N,) uint16, opponent_elo (N,) uint16 (0 = unrated), rule50 (N,) uint8,
        mate_plies (N,) uint16: plies to mate counting the move played if the game ends in checkmate, else 0)."""

class Tablebase:
    """Depth-to-mate tablebases for pawnless endgames up to 4 pieces (50-move rule ignored).
    Build the files with `dtm-build <dir>` (rust/tools/dtm-build)."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        """Loads every *.dtm file in the directory path (none if None). Raises OSError if unreadable."""
    def build(self, endgame: str) -> None:
        """Builds the table for an endgame such as "KQvKR" (either orientation), and the smaller ones
        it reaches by captures, if not loaded yet. Raises ValueError for pawns or more than 4 pieces."""
    @property
    def endgames(self) -> list[str]:
        """Endgames with a table, smallest first, e.g. ["KQvK", "KQvKR"]."""
    def probe_dtm(self, fen: str) -> int | None:
        """Plies to mate for the side to move: positive (odd) if it mates, zero or negative (even) if it
        is mated (0 = checkmated now), None for a draw. Raises ValueError if the position has pawns,
        more than 4 pieces, no loaded table, or is illegal."""
    def best_moves(self, fen: str) -> list[str]:
        """Legal moves (UCI) that keep the best result: the fastest mates, the slowest losses, or the
        drawing moves. Empty if there is no legal move. Raises ValueError like probe_dtm."""
