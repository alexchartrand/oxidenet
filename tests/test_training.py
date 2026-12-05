import pytest

torch = pytest.importorskip("torch")

from oxidenet.game import NUM_PLANES, POLICY_SIZE  # noqa: E402
from oxidenet.models import DRAW, LOSS, MLP, WIN, expected_score  # noqa: E402
from oxidenet.training import Meter, compute_losses  # noqa: E402


def make_batch(n: int = 6) -> dict[str, torch.Tensor]:
    legal = torch.zeros(n, POLICY_SIZE, dtype=torch.bool)
    legal[:, :10] = True
    return {
        "planes": torch.randint(0, 2, (n, NUM_PLANES, 8, 8), dtype=torch.uint8),
        "legal": legal,
        "policy": torch.randint(0, 10, (n,)),
        "value": torch.tensor([1, 0, -1] * (n // 3), dtype=torch.int8),
    }


def test_model_outputs_policy_and_value() -> None:
    policy, value = MLP(hidden=32, depth=1)(torch.zeros(4, NUM_PLANES, 8, 8))
    assert policy.shape == (4, POLICY_SIZE) and value.shape == (4, 3)


def test_expected_score() -> None:
    assert expected_score(torch.tensor([0.0, 0.0, 0.0])).item() == pytest.approx(0.0)
    assert expected_score(torch.tensor([10.0, 0.0, 0.0])).item() == pytest.approx(1.0, abs=1e-3)


def test_losses_combine_policy_and_value() -> None:
    torch.manual_seed(0)
    losses = compute_losses(MLP(hidden=32, depth=1), make_batch(), torch.device("cpu"), value_weight=0.25)
    assert losses.value_target.tolist() == [WIN, DRAW, LOSS, WIN, DRAW, LOSS]
    assert losses.total.item() == pytest.approx(losses.policy.item() + 0.25 * losses.value.item())
    assert torch.isinf(losses.policy_logits[:, 10:]).all()


def test_meter_summary() -> None:
    torch.manual_seed(0)
    meter = Meter()
    for _ in range(2):
        meter.update(compute_losses(MLP(hidden=32, depth=1), make_batch(), torch.device("cpu")).detach())
    m = meter.summary()
    assert meter.n == 12
    assert m["loss"] == pytest.approx(m["policy_loss"] + m["value_loss"])
    assert 0 <= m["value_acc"] <= 1 and 0 <= m["top1"] <= m["top5"] <= 1
