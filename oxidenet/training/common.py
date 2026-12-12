"""What the trainers share."""

from __future__ import annotations

from pathlib import Path

from oxidenet.config import RunConfig, to_yaml


def save_config(out: Path, config: RunConfig, command: str) -> None:
    """Creates the run directory `out` with its config.yaml: `command --config <it>` starts the same run again."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(f"# {command} --config {out / 'config.yaml'}\n{to_yaml(config)}")
