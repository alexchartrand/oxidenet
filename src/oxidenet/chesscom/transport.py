"""HTTP layer: gzip, retries on rate limiting, error mapping, model validation."""

from __future__ import annotations

import time
from typing import Self

import httpx
from pydantic import BaseModel, ValidationError

from .exceptions import (
    ChessComHTTPError,
    NotFoundError,
    RateLimitError,
    ResponseValidationError,
)

BASE_URL = "https://api.chess.com/pub"
DEFAULT_USER_AGENT = "oxidenet/0.1"


class Transport:
    """Performs serial GET requests against the chess.com API.

    chess.com allows unlimited *serial* requests but may answer 429 to parallel
    ones, so 429s are retried with backoff (honouring ``Retry-After``).
    """

    def __init__(
        self,
        *,
        base_url: str = BASE_URL,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout: float = 30.0,
        max_retries: int = 5,
        client: httpx.Client | None = None,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=base_url,
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip"},
            timeout=timeout,
            follow_redirects=True,
        )
        self._max_retries = max_retries

    # ---- lifecycle ---------------------------------------------------------- #

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- requests ----------------------------------------------------------- #

    def get(self, path: str) -> httpx.Response:
        """GET ``path`` (relative to the base URL, or absolute)."""
        for attempt in range(self._max_retries + 1):
            response = self._client.get(path)
            if response.status_code != 429:
                break
            if attempt < self._max_retries:
                time.sleep(self._retry_delay(response, attempt))
        self._raise_for_status(response)
        return response

    def get_model[M: BaseModel](self, path: str, model: type[M]) -> M:
        """GET ``path`` and validate the JSON body into ``model``."""
        response = self.get(path)
        try:
            return model.model_validate_json(response.content)
        except ValidationError as e:
            raise ResponseValidationError(str(response.url), e) from e

    def get_text(self, path: str) -> str:
        return self.get(path).text

    # ---- helpers ------------------------------------------------------------ #

    @staticmethod
    def _retry_delay(response: httpx.Response, attempt: int) -> float:
        try:
            return float(response.headers["Retry-After"])
        except KeyError, ValueError:
            return float(2**attempt)

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        if response.is_success:
            return
        url, code = str(response.url), response.status_code
        match code:
            case 404 | 410:
                raise NotFoundError(url, code)
            case 429:
                raise RateLimitError(url, code)
            case _:
                raise ChessComHTTPError(url, code)
