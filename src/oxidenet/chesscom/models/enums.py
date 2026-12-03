from __future__ import annotations

from enum import StrEnum


class GameResult(StrEnum):
    WIN = "win"
    CHECKMATED = "checkmated"
    AGREED = "agreed"
    REPETITION = "repetition"
    TIMEOUT = "timeout"
    RESIGNED = "resigned"
    STALEMATE = "stalemate"
    LOSE = "lose"
    INSUFFICIENT = "insufficient"
    FIFTY_MOVE = "50move"
    ABANDONED = "abandoned"
    ABORTED = "aborted"
    KING_OF_THE_HILL = "kingofthehill"
    THREE_CHECK = "threecheck"
    TIME_VS_INSUFFICIENT = "timevsinsufficient"
    BUGHOUSE_PARTNER_LOSE = "bughousepartnerlose"

    @property
    def is_win(self) -> bool:
        return self is GameResult.WIN

    @property
    def is_draw(self) -> bool:
        return self in _DRAWS

    @property
    def is_loss(self) -> bool:
        return not (self.is_win or self.is_draw)


_DRAWS = frozenset(
    {
        GameResult.AGREED,
        GameResult.REPETITION,
        GameResult.STALEMATE,
        GameResult.INSUFFICIENT,
        GameResult.FIFTY_MOVE,
        GameResult.TIME_VS_INSUFFICIENT,
    }
)


class TimeClass(StrEnum):
    DAILY = "daily"
    RAPID = "rapid"
    BLITZ = "blitz"
    BULLET = "bullet"


class Rules(StrEnum):
    CHESS = "chess"
    CHESS960 = "chess960"
    BUGHOUSE = "bughouse"
    KING_OF_THE_HILL = "kingofthehill"
    THREE_CHECK = "threecheck"
    CRAZYHOUSE = "crazyhouse"


class Color(StrEnum):
    WHITE = "white"
    BLACK = "black"
