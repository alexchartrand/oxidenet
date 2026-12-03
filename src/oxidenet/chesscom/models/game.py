from __future__ import annotations

from datetime import datetime

from pydantic import Field, HttpUrl

from .base import ChessComModel
from .enums import Color, GameResult, Rules, TimeClass


class GamePlayer(ChessComModel):
    username: str
    rating: int
    result: GameResult
    api_id: HttpUrl = Field(alias="@id")
    uuid: str | None = None


class Accuracies(ChessComModel):
    white: float
    black: float


class Game(ChessComModel):
    """A finished game, as returned by the monthly archives."""

    url: HttpUrl
    pgn: str | None = None
    time_control: str
    start_time: datetime | None = None  # only present for daily games
    end_time: datetime
    rated: bool
    accuracies: Accuracies | None = None
    tcn: str | None = None
    uuid: str
    initial_setup: str | None = None
    fen: str
    time_class: TimeClass
    rules: Rules
    white: GamePlayer
    black: GamePlayer
    eco: HttpUrl | None = None
    tournament: HttpUrl | None = None
    match: HttpUrl | None = None

    def color_of(self, username: str) -> Color:
        """Color played by ``username`` (case-insensitive)."""
        u = username.lower()
        if self.white.username.lower() == u:
            return Color.WHITE
        if self.black.username.lower() == u:
            return Color.BLACK
        raise ValueError(f"{username!r} did not play in {self.url}")

    def side(self, color: Color) -> GamePlayer:
        return self.white if color is Color.WHITE else self.black

    def player(self, username: str) -> GamePlayer:
        """The side played by ``username``."""
        return self.side(self.color_of(username))

    def opponent(self, username: str) -> GamePlayer:
        """The side played against ``username``."""
        color = self.color_of(username)
        return self.side(Color.BLACK if color is Color.WHITE else Color.WHITE)


class OngoingGame(ChessComModel):
    """A daily game still in progress."""

    url: HttpUrl
    move_by: datetime | None = None
    pgn: str | None = None
    time_control: str
    last_activity: datetime
    rated: bool
    turn: Color
    fen: str
    start_time: datetime | None = None
    time_class: TimeClass
    rules: Rules
    white: HttpUrl
    black: HttpUrl
    draw_offer: str | None = None
    tournament: HttpUrl | None = None
    match: HttpUrl | None = None


class GameToMove(ChessComModel):
    url: HttpUrl
    move_by: datetime | None = None
    last_activity: datetime | None = None
    draw_offer: bool | None = None


class ArchiveMonth(ChessComModel):
    """One month of a player's game archive."""

    url: HttpUrl

    @property
    def year(self) -> int:
        return int(self._parts[-2])

    @property
    def month(self) -> int:
        return int(self._parts[-1])

    @property
    def _parts(self) -> list[str]:
        return str(self.url).rstrip("/").split("/")


# ---- Response envelopes (internal) ---------------------------------------- #


class OngoingGamesResponse(ChessComModel):
    games: list[OngoingGame]


class GamesToMoveResponse(ChessComModel):
    games: list[GameToMove]


class ArchivesResponse(ChessComModel):
    archives: list[HttpUrl]

    def months(self) -> list[ArchiveMonth]:
        return [ArchiveMonth(url=url) for url in self.archives]


class MonthlyGamesResponse(ChessComModel):
    games: list[Game]
