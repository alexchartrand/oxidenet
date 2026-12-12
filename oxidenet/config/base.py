"""What every config section shares: how options are declared, checked and printed."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.fields import FieldInfo


class Section(BaseModel):
    """A group of options. Unknown options are errors."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


def option(default: Any, help: str, *, locked: bool = False, size: bool = False, **limits: Any) -> Any:
    """An option with its description and limits (pydantic's `gt`, `ge`...); `...` as default: required.

    `locked`: fixed for the life of a run, so `--resume` refuses to change it (it defines the data split, the
    learning-rate schedule or the network). `size`: a layer size, which is also locked and which `--init-from`
    takes from the checkpoint."""
    if isinstance(default, bool):
        limits["strict"] = True  # `amp: 1` is more likely a mistake than a yes
    return Field(default, description=help, json_schema_extra={"locked": locked or size, "size": size}, **limits)


def marked(field: FieldInfo, mark: str) -> bool:
    extra = field.json_schema_extra
    return isinstance(extra, dict) and bool(extra.get(mark))


class RunConfig(Section):
    """The settings of one trainer, in sections."""

    DEFAULT_MODEL: ClassVar[str]
    """`model.name` when it isn't given."""
    MODEL_DEFAULTS: ClassVar[dict[str, dict[str, Any]]] = {}
    """Per network, this trainer's defaults where they differ from the network's own."""

    @model_validator(mode="before")
    @classmethod
    def _fill_model(cls, values: dict[str, Any]) -> dict[str, Any]:
        model = dict(values.get("model") or {})
        name = model.setdefault("name", cls.DEFAULT_MODEL)
        return {"data": {}, **values, "model": {**cls.MODEL_DEFAULTS.get(name, {}), **model}}

    def options(self) -> Iterator[tuple[str, str, FieldInfo, Any]]:
        """(section, option, declaration, value) of every option."""
        for section in type(self).model_fields:
            part = getattr(self, section)
            for name, field in type(part).model_fields.items():
                yield section, name, field, getattr(part, name)


def _flow(value: Any) -> str:
    """One value as YAML on one line."""
    return yaml.safe_dump([value], default_flow_style=True, width=10_000).strip()[1:-1]


def to_yaml(config: RunConfig, *, describe: bool = False) -> str:
    """The config as a YAML file that `--config` reads back, with every option's description if `describe`."""
    values = config.model_dump(mode="json")
    lines: list[str] = []
    section = None
    for name, key, field, _ in config.options():
        if name != section:
            lines += ["", f"{name}:"] if lines else [f"{name}:"]
            section = name
        line = f"  {key}: {_flow(values[name][key])}"
        lines.append(f"{line:<36}  # {field.description}" if describe and field.description else line)
    return "\n".join(lines) + "\n"
