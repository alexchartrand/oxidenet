"""Putting a run's config together from its checkpoint, a YAML file and `section.option=value` overrides."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from .base import RunConfig, marked
from .models import parse_model_config

Nested = dict[str, dict[str, Any]]


class ConfigError(ValueError):
    """Bad settings, with a message for the user."""


def load_config[C: RunConfig](
    cls: type[C],
    file: Path | None = None,
    overrides: Sequence[str] = (),
    *,
    resume: Mapping[str, Any] | None = None,
    init_from: Mapping[str, Any] | None = None,
    fill_required: bool = False,
) -> C:
    """The settings of a run, from (lowest to highest priority) the defaults, the config of the run being
    resumed, the YAML `file` and the `overrides`.

    `resume` and `init_from` are configs saved in checkpoints (`oxidenet.checkpoint.run_config`). Resuming, changing
    a locked option is an error. With `init_from`, only the layer sizes come from the checkpoint, and changing them
    is an error too: none of the saved weights would fit. `fill_required` puts a placeholder in required options
    that aren't given, to print a config."""
    given = _merge(_read(file) if file else {}, _parse_overrides(overrides))
    if fill_required and cls.model_fields["data"].is_required():
        given = _merge({"data": {"path": "REQUIRED"}}, given)
    if init_from is not None:
        given = _with_sizes(cls, given, init_from["model"])
    if resume is None:
        return _validate(cls, given)

    name = given.get("model", {}).get("name", resume["model"]["name"])
    if name != resume["model"]["name"]:
        raise ConfigError(f"model.name was {resume['model']['name']} in the run being resumed and can't be changed")
    saved = _validate(cls, resume)
    config = _validate(cls, _merge(resume, given))
    for (section, key, field, old), (*_, new) in zip(saved.options(), config.options()):
        if marked(field, "locked") and new != old:
            raise ConfigError(f"{section}.{key} was {old} in the run being resumed and can't be changed")
    return config


def _with_sizes(cls: type[RunConfig], given: Nested, saved_model: Mapping[str, Any]) -> Nested:
    """`given` with the layer sizes of the checkpoint's network. A LoopNet checkpoint can start a ThinkNet,
    as its prior (without its looped block, if asked); otherwise the networks must be the same."""
    saved = parse_model_config(saved_model)
    model = dict(given.get("model", {}))
    accepts = cls.DEFAULT_MODEL if cls.DEFAULT_MODEL == "thinknet" else saved.name
    name = model.setdefault("name", accepts)
    if name != saved.name and (name, saved.name) != ("thinknet", "loopnet"):
        raise ConfigError(f"--init-from: can't start a {name} from a {saved.name} checkpoint")
    fields = type(parse_model_config({"name": name})).model_fields
    sizes = {
        key: getattr(saved, key)
        for key, field in type(saved).model_fields.items()
        if key != "name" and marked(field, "size") and key in fields
    }
    merged = _merge(given, {"model": {**sizes, **model}})
    config = _validate(cls, merged)
    for key, size in sizes.items():
        if key == "loop_layers" and name != saved.name and config.model.loop_layers == 0:  # type: ignore[union-attr]
            if config.model.prior_iterations:  # type: ignore[union-attr]
                raise ConfigError("model.loop_layers=0 drops the LoopNet's looped block: set model.prior_iterations=0")
            continue
        if getattr(config.model, key) != size:  # type: ignore[attr-defined]
            raise ConfigError(f"model.{key} was {size} in the run of --init-from and can't be changed")
    return merged


def _read(path: Path) -> Nested:
    try:
        values = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"can't read {path}: {e}") from e
    if not isinstance(values, dict) or not all(isinstance(v, dict) for v in values.values()):
        raise ConfigError(f"{path} must hold sections of options, e.g. `training:` then `  epochs: 1`")
    return values


def _parse_overrides(overrides: Sequence[str]) -> Nested:
    out: Nested = {}
    for text in overrides:
        path, equals, value = text.partition("=")
        section, dot, key = path.partition(".")
        if not (equals and dot and section and key):
            raise ConfigError(f"{text!r} isn't `section.option=value`, e.g. `training.epochs=2`")
        try:
            out.setdefault(section, {})[key.replace("-", "_")] = yaml.safe_load(value)
        except yaml.YAMLError as e:
            raise ConfigError(f"{path}: can't read {value!r}") from e
    return out


def _merge(low: Mapping[str, Any], high: Mapping[str, Any]) -> Nested:
    """The options of both, `high`'s where both have one."""
    return {s: {**(low.get(s) or {}), **(high.get(s) or {})} for s in [*low, *(s for s in high if s not in low)]}


def _validate[C: RunConfig](cls: type[C], values: Mapping[str, Any]) -> C:
    try:
        return cls.model_validate(dict(values))
    except ValidationError as e:
        raise ConfigError("\n".join(_message(error) for error in e.errors())) from e


def _message(error: Mapping[str, Any]) -> str:
    loc = [str(part) for part in error["loc"]]
    if len(loc) > 2 and loc[0] == "model":
        del loc[1]  # the network's name
    path = ".".join(loc)
    if error["type"] == "extra_forbidden":
        return f"{path}: unknown option"
    if error["type"] == "missing":
        return f"{path}: required"
    text = error["msg"].removeprefix("Value error, ")
    return f"{path}: {text}, not {error['input']!r}" if path else text
