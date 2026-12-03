from __future__ import annotations

from typing import Self

from .resources import GamesResource, PlayersResource
from .transport import Transport


class ChessComClient:
    """Entry point for the chess.com Published-Data API.

    Usage::

        with ChessComClient() as api:
            profile = api.players.profile("hikaru")
            games = api.games.all("hikaru")

    Players are identified by their (case-insensitive) username.
    """

    def __init__(self, transport: Transport | None = None, **transport_options) -> None:
        if transport is not None and transport_options:
            raise TypeError("pass either a transport or transport options, not both")
        self._transport = transport or Transport(**transport_options)
        self.players = PlayersResource(self._transport)
        self.games = GamesResource(self._transport)

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
