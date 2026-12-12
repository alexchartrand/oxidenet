"""The settings of every run, as typed sections read from YAML files and `section.option=value` overrides.

Each option is declared once, with its type, default, limits and description: `oxidenet train <trainer>
--print-config` lists them. This package doesn't import torch.
"""

from .base import RunConfig, to_yaml
from .load import ConfigError, load_config
from .models import LoopNetConfig, MlpConfig, ModelConfig, ThinkNetConfig, parse_model_config
from .policy import PolicyConfig
from .sandbox import SandboxConfig
from .thinknet import ThinkNetTrainConfig

__all__ = [
    "ConfigError",
    "LoopNetConfig",
    "MlpConfig",
    "ModelConfig",
    "PolicyConfig",
    "RunConfig",
    "SandboxConfig",
    "ThinkNetConfig",
    "ThinkNetTrainConfig",
    "load_config",
    "parse_model_config",
    "to_yaml",
]
