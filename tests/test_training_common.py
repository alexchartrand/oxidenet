import json

import pytest
import torch

from oxidenet.checkpoint import load_model
from oxidenet.config import SandboxConfig, load_config
from oxidenet.models import build_model
from oxidenet.training.common import log_metrics, save_generation


@pytest.mark.parametrize(("every", "kept"), [(2, [2, 4, 5]), (0, [5]), (1, [1, 2, 3, 4, 5])])
def test_generations_keep_weights_and_last_keeps_the_optimizer(tmp_path, every, kept):
    config = load_config(
        SandboxConfig, overrides=["model.name=mlp", "model.hidden=8", "model.depth=1", "training.generations=5"]
    )
    model = build_model(config.model)
    optimizer = model.make_optimizer(1e-3)
    for gen in range(1, 6):
        save_generation(tmp_path, model, optimizer, config, gen, every=every, last=gen == 5)
    assert sorted(p.name for p in tmp_path.iterdir()) == [*(f"gen-{g:03d}.pt" for g in kept), "last.pt"]

    weights = torch.load(tmp_path / "gen-005.pt", weights_only=False)
    last = torch.load(tmp_path / "last.pt", weights_only=False)
    assert "optimizer" not in weights and "optimizer" in last and last["generation"] == 5
    for name in ("gen-005.pt", "last.pt"):
        loaded = load_model(tmp_path / name).state_dict()
        assert all(torch.equal(loaded[k], v) for k, v in model.state_dict().items())


def test_log_metrics_writes_nan_as_null(tmp_path):
    log_metrics(tmp_path, {"generation": 1, "x": float("nan")})
    log_metrics(tmp_path, {"generation": 2, "x": 0.5})
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert rows == [{"generation": 1, "x": None}, {"generation": 2, "x": 0.5}]
