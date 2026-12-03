from __future__ import annotations

from ..models import PlayerProfile, PlayerStats
from .base import Resource


class PlayersResource(Resource):
    """``/player/{username}`` endpoints."""

    def profile(self, username: str) -> PlayerProfile:
        return self._transport.get_model(self._player_path(username), PlayerProfile)

    def stats(self, username: str) -> PlayerStats:
        return self._transport.get_model(f"{self._player_path(username)}/stats", PlayerStats)
