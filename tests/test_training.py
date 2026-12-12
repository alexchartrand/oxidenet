import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from test_data import FOOLS_MATE, _write_oxg

from oxidenet.config import PolicyConfig, load_config
from oxidenet.data import OxgDataset
from oxidenet.game import NUM_PLANES, POLICY_SIZE
from oxidenet.models import DRAW, LOSS, MLP, WIN, expected_score
from oxidenet.training import Meter, Trainer, compute_losses


def make_batch(n: int = 6) -> dict[str, torch.Tensor]:
    legal = torch.zeros(n, POLICY_SIZE, dtype=torch.bool)
    legal[:, :10] = True
    return {
        "planes": torch.randint(0, 2, (n, NUM_PLANES, 8, 8), dtype=torch.uint8),
        "legal": legal,
        "policy": torch.randint(0, 10, (n,)),
        "value": torch.tensor([1, 0, -1] * (n // 3), dtype=torch.int8),
        "mate_plies": torch.zeros(n, dtype=torch.int32),
    }


def test_model_outputs_policy_and_value() -> None:
    policy, value, moves_left = MLP(hidden=32, depth=1)(torch.zeros(4, NUM_PLANES, 8, 8))
    assert policy.shape == (4, POLICY_SIZE) and value.shape == (4, 3) and moves_left is None
    assert MLP(hidden=32, depth=1, moves_left=True)(torch.zeros(4, NUM_PLANES, 8, 8))[2].shape == (4, POLICY_SIZE)


def test_expected_score() -> None:
    assert expected_score(torch.tensor([0.0, 0.0, 0.0])).item() == pytest.approx(0.0)
    assert expected_score(torch.tensor([10.0, 0.0, 0.0])).item() == pytest.approx(1.0, abs=1e-3)


def test_losses_combine_policy_and_value() -> None:
    torch.manual_seed(0)
    losses = compute_losses(MLP(hidden=32, depth=1), make_batch(), torch.device("cpu"), value_weight=0.25)
    assert losses.value_target.tolist() == [WIN, DRAW, LOSS, WIN, DRAW, LOSS]
    assert losses.total.item() == pytest.approx(losses.policy.item() + 0.25 * losses.value.item())
    assert torch.isinf(losses.policy_logits[:, 10:]).all()


def test_moves_left_loss_targets_the_move_played_in_mated_games() -> None:
    from oxidenet.training.policy import moves_left_loss

    policy = torch.tensor([2, 5, 7])
    mate_plies = torch.tensor([3, 0, 1])  # plies to mate after the move: 2, (no mate), 0
    outputs = torch.zeros(1, 3, POLICY_SIZE)
    outputs[0, 0, 2] = math.log1p(2)
    outputs[0, 1, 5] = 100.0  # not a mated game: ignored
    assert moves_left_loss(outputs, policy, mate_plies).item() == pytest.approx(0.0)
    outputs[0, 2, 7] = 0.5  # target log1p(0) = 0: Huber 0.5 * 0.5**2, averaged over the 2 mated positions
    assert moves_left_loss(outputs, policy, mate_plies).item() == pytest.approx(0.125 / 2)
    assert moves_left_loss(outputs, policy, torch.zeros(3, dtype=torch.long)).item() == 0.0


def test_moves_left_weight_adds_to_the_total() -> None:
    torch.manual_seed(0)
    batch = make_batch()
    batch["mate_plies"] = torch.tensor([5, 0, 4, 1, 0, 2], dtype=torch.int32)
    losses = compute_losses(MLP(hidden=32, depth=1, moves_left=True), batch, torch.device("cpu"), moves_left_weight=0.3)
    assert losses.moves_left.item() > 0
    assert losses.total.item() == pytest.approx(
        losses.policy.item() + losses.value.item() + 0.3 * losses.moves_left.item()
    )


def test_meter_summary() -> None:
    torch.manual_seed(0)
    meter = Meter()
    for _ in range(2):
        meter.update(compute_losses(MLP(hidden=32, depth=1), make_batch(), torch.device("cpu")).detach())
    m = meter.summary()
    assert meter.n == 12
    assert m["loss"] == pytest.approx(m["policy_loss"] + m["value_loss"])
    assert 0 <= m["value_acc"] <= 1 and 0 <= m["top1"] <= m["top5"] <= 1


def train_config(data: Path, **options: int) -> PolicyConfig:
    """Options named `section__option`."""
    overrides = [f"{k.replace('__', '.')}={v}" for k, v in options.items()]
    return load_config(PolicyConfig, None, [f"data.path={data}", "logging.every=1000", *overrides])


def make_trainer(data: Path, out: Path, save_every: int = 0) -> Trainer:
    torch.manual_seed(0)
    model = MLP(hidden=16, depth=1)
    ds = OxgDataset(data, batch_size=1)
    config = train_config(data, training__epochs=2, training__warmup_steps=2, logging__save_every=save_every)
    return Trainer(model, model.make_optimizer(), ds, ds, out, torch.device("cpu"), config)


def test_resume_mid_epoch_matches_uninterrupted_run(tmp_path: Path) -> None:
    data = tmp_path / "games.oxg"
    _write_oxg(data, [(FOOLS_MATE, 1500, 2)])

    reference = make_trainer(data, tmp_path / "ref")
    reference.fit()

    # 4 positions per epoch: interrupt the second epoch after its third batch, with a save after the first.
    interrupted = make_trainer(data, tmp_path / "run", save_every=5)
    step = interrupted.train_step

    def crash_at_7(batch: dict[str, torch.Tensor]):
        if interrupted.progress.step == 7:
            raise KeyboardInterrupt
        return step(batch)

    interrupted.train_step = crash_at_7  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        interrupted.fit()

    resumed = make_trainer(data, tmp_path / "run", save_every=5)
    resumed.resume(tmp_path / "run" / "last.pt")
    assert (resumed.progress.epoch, resumed.progress.batch_in_epoch, resumed.progress.step) == (1, 1, 5)
    assert max(r["step"] for r in resumed.history.rows) <= 5
    resumed.fit()

    assert resumed.progress.step == reference.progress.step == 8
    for a, b in zip(reference.model.state_dict().values(), resumed.model.state_dict().values()):
        torch.testing.assert_close(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_amp_training_on_cuda(tmp_path: Path) -> None:
    data = tmp_path / "games.oxg"
    _write_oxg(data, [(FOOLS_MATE, 1500, 2)])
    torch.manual_seed(0)
    device = torch.device("cuda")
    model = MLP(hidden=64, depth=2).to(device)
    ds = OxgDataset(data, batch_size=2)
    config = train_config(data, training__epochs=3, training__warmup_steps=1, logging__save_every=1)
    trainer = Trainer(model, model.make_optimizer(), ds, ds, tmp_path / "run", device, config)
    assert trainer.amp
    best = trainer.fit()
    assert math.isfinite(best) and trainer.scaler.get_scale() > 0

    resumed = Trainer(model, model.make_optimizer(), ds, ds, tmp_path / "run", device, config)
    resumed.resume(tmp_path / "run" / "last.pt")
    assert resumed.scaler.get_scale() == trainer.scaler.get_scale()


class _Net(torch.nn.Module):
    def __init__(self, inputs: int, head: bool = False) -> None:
        super().__init__()
        self.embed = torch.nn.Linear(inputs, 4)
        self.out = torch.nn.Linear(4, 2)
        if head:
            self.extra = torch.nn.Linear(4, 1)


def test_init_weights_loads_widens_and_keeps_new_layers(tmp_path: Path) -> None:
    from oxidenet.checkpoint import init_weights

    old = _Net(inputs=3)
    torch.save({"model": old.state_dict()}, tmp_path / "best.pt")
    new = _Net(inputs=5, head=True)
    extra_before = new.extra.weight.clone()
    report = init_weights(tmp_path / "best.pt", new)

    assert torch.equal(new.out.weight, old.out.weight) and torch.equal(new.embed.bias, old.embed.bias)
    assert torch.equal(new.embed.weight[:, :3], old.embed.weight)
    assert torch.count_nonzero(new.embed.weight[:, 3:]) == 0
    assert torch.equal(new.extra.weight, extra_before)
    assert report.widened == ["embed.weight"]
    assert sorted(report.fresh) == ["extra.bias", "extra.weight"]
    assert report.reset == [] and report.dropped == []
    # Zero weights on the new inputs: the network computes what the saved one did.
    x = torch.randn(2, 3)
    padded = torch.cat([x, torch.randn(2, 2)], dim=1)
    assert torch.allclose(new.out(new.embed(padded)), old.out(old.embed(x)))


def test_history_written_before_a_new_column_is_rewritten(tmp_path: Path) -> None:
    from oxidenet.training import History

    path = tmp_path / "metrics.csv"
    path.write_text("split,step,epoch,loss\ntrain,1,0.1,3.5\n")
    history = History.load(path)
    history.add("train", 2, 0.2, {"loss": 3.0, "moves_left_loss": 0.4})
    rows = History.load(path).rows
    assert [r["loss"] for r in rows] == [3.5, 3.0]
    assert "moves_left_loss" not in rows[0] and rows[1]["moves_left_loss"] == 0.4
