from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ChessComModel(BaseModel):
    """Base for all API models: immutable, populated by field name or alias."""

    model_config = ConfigDict(populate_by_name=True, frozen=True)
