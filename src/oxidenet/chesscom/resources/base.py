from __future__ import annotations

from ..transport import Transport


class Resource:
    """A group of related endpoints sharing one transport."""

    def __init__(self, transport: Transport) -> None:
        self._transport = transport

    @staticmethod
    def _player_path(username: str) -> str:
        return f"/player/{username.strip().lower()}"
