"""Exceptions raised by the chess.com client."""

from __future__ import annotations


class ChessComError(Exception):
    """Base class for every error raised by this package."""


class ChessComHTTPError(ChessComError):
    """The API answered with an unexpected HTTP status."""

    def __init__(self, url: str, status_code: int, message: str | None = None) -> None:
        self.url = url
        self.status_code = status_code
        super().__init__(message or f"HTTP {status_code} for {url}")


class NotFoundError(ChessComHTTPError):
    """The requested resource (e.g. a player) does not exist."""


class RateLimitError(ChessComHTTPError):
    """Still rate limited (HTTP 429) after all retries."""


class ResponseValidationError(ChessComError):
    """The API response did not match the expected model."""

    def __init__(self, url: str, cause: Exception) -> None:
        self.url = url
        super().__init__(f"Invalid response from {url}: {cause}")
