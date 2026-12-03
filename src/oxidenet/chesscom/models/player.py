from __future__ import annotations

from datetime import datetime

from pydantic import Field, HttpUrl

from .base import ChessComModel


class PlayerProfile(ChessComModel):
    player_id: int
    api_id: HttpUrl = Field(alias="@id")
    url: HttpUrl
    username: str
    name: str | None = None
    title: str | None = None
    avatar: HttpUrl | None = None
    followers: int
    country: HttpUrl
    location: str | None = None
    last_online: datetime
    joined: datetime
    status: str
    is_streamer: bool
    verified: bool
    league: str | None = None
    fide: int | None = None
    twitch_url: HttpUrl | None = None
    streaming_platforms: list[dict] = Field(default_factory=list)

    @property
    def country_code(self) -> str:
        """ISO country code, e.g. ``"CA"``."""
        return str(self.country).rstrip("/").rsplit("/", 1)[-1]


class RatingSnapshot(ChessComModel):
    rating: int
    date: datetime
    rd: int | None = None
    game: HttpUrl | None = None


class Record(ChessComModel):
    win: int
    loss: int
    draw: int
    time_per_move: int | None = None
    timeout_percent: float | None = None

    @property
    def total(self) -> int:
        return self.win + self.loss + self.draw

    @property
    def score(self) -> float:
        """Points per game (win = 1, draw = 0.5), 0.0 if no games."""
        return (self.win + self.draw / 2) / self.total if self.total else 0.0


class TournamentStats(ChessComModel):
    points: float | None = None
    withdraw: int | None = None
    count: int | None = None
    highest_finish: int | None = None


class GameTypeStats(ChessComModel):
    last: RatingSnapshot | None = None
    best: RatingSnapshot | None = None
    record: Record | None = None
    tournament: TournamentStats | None = None


class TacticsStats(ChessComModel):
    highest: RatingSnapshot | None = None
    lowest: RatingSnapshot | None = None


class PuzzleRushScore(ChessComModel):
    total_attempts: int
    score: int


class PuzzleRushStats(ChessComModel):
    best: PuzzleRushScore | None = None
    daily: PuzzleRushScore | None = None


class PlayerStats(ChessComModel):
    chess_daily: GameTypeStats | None = None
    chess960_daily: GameTypeStats | None = None
    chess_rapid: GameTypeStats | None = None
    chess_blitz: GameTypeStats | None = None
    chess_bullet: GameTypeStats | None = None
    tactics: TacticsStats | None = None
    puzzle_rush: PuzzleRushStats | None = None
    fide: int | None = None
