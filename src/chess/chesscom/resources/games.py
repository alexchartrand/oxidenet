from __future__ import annotations

from collections.abc import Iterator

from ..models import ArchiveMonth, Game, GameToMove, OngoingGame
from ..models.game import (
    ArchivesResponse,
    GamesToMoveResponse,
    MonthlyGamesResponse,
    OngoingGamesResponse,
)
from .base import Resource


class GamesResource(Resource):
    """``/player/{username}/games...`` endpoints."""

    def current(self, username: str) -> list[OngoingGame]:
        """Daily games currently in progress."""
        path = f"{self._player_path(username)}/games"
        return self._transport.get_model(path, OngoingGamesResponse).games

    def to_move(self, username: str) -> list[GameToMove]:
        """Daily games where it is the player's turn to move."""
        path = f"{self._player_path(username)}/games/to-move"
        return self._transport.get_model(path, GamesToMoveResponse).games

    def archives(self, username: str) -> list[ArchiveMonth]:
        """Every month the player has games in, oldest first."""
        path = f"{self._player_path(username)}/games/archives"
        return self._transport.get_model(path, ArchivesResponse).months()

    def monthly(self, username: str, year: int, month: int) -> list[Game]:
        return self._transport.get_model(self._month_path(username, year, month), MonthlyGamesResponse).games

    def monthly_pgn(self, username: str, year: int, month: int) -> str:
        """All games of a month as a single multi-game PGN."""
        return self._transport.get_text(f"{self._month_path(username, year, month)}/pgn")

    def iter_all(self, username: str) -> Iterator[Game]:
        """Yield every finished game of the player, oldest month first."""
        for archive in self.archives(username):
            yield from self.monthly(username, archive.year, archive.month)

    def all(self, username: str) -> list[Game]:
        """Load every finished game of the player."""
        return list(self.iter_all(username))

    def _month_path(self, username: str, year: int, month: int) -> str:
        if not 1 <= month <= 12:
            raise ValueError(f"month must be in 1..12, got {month}")
        return f"{self._player_path(username)}/games/{year:04d}/{month:02d}"
