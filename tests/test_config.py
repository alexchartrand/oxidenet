from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from oxidenet.cli import main
from oxidenet.config import (
    ConfigError,
    LoopNetConfig,
    MlpConfig,
    PolicyConfig,
    SandboxConfig,
    ThinkNetTrainConfig,
    load_config,
    to_yaml,
)
from oxidenet.config.legacy import convert
from oxidenet.models import MLP, build_model

ROOT = Path(__file__).parents[1]


def policy(*overrides: str, **kwargs) -> PolicyConfig:
    return load_config(PolicyConfig, None, ["data.path=games.oxg", *overrides], **kwargs)


def saved(*overrides: str) -> dict:
    """The config of a run, as its checkpoints store it."""
    return policy(*overrides).model_dump(mode="json")


@pytest.fixture
def run() -> dict:
    return saved("data.min_elo=2000", "training.epochs=5", "logging.every=7")


def resume(run: dict, *overrides: str, file: Path | None = None) -> PolicyConfig:
    return load_config(PolicyConfig, file, overrides, resume=run)


# Options.


def test_defaults_and_types() -> None:
    config = policy("training.lr=1e-4", "data.endgames=end.oxg")
    assert config.data.path == Path("games.oxg") and config.data.endgames == Path("end.oxg")
    assert (config.training.lr, config.training.epochs, config.data.min_elo) == (1e-4, 10, 1800)
    assert isinstance(config.model, LoopNetConfig) and config.model.moves_left


def test_the_data_path_is_required() -> None:
    for cls in (PolicyConfig, ThinkNetTrainConfig):
        with pytest.raises(ConfigError, match=r"data\.path: required"):
            load_config(cls)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("training.epoch=3", "training.epoch: unknown option"),
        ("trainng.epochs=3", "trainng: unknown option"),
        ("training.epochs=three", "training.epochs: .*integer"),
        ("training.epochs=[1, 2]", "training.epochs: .*integer"),
        ("training.amp=1", "training.amp: .*boolean"),
        ("training.lr=0", "training.lr: .*greater than 0"),
        ("training.moves_left_weight=-1", "training.moves_left_weight"),
        ("model.hidden=64", "model.hidden: unknown option"),  # an MLP option
        ("model.name=resnet", "model: .*resnet"),
        ("epochs=3", "section.option=value"),
        ("training.epochs", "section.option=value"),
    ],
)
def test_bad_options(override: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        policy(override)


def test_each_network_has_its_own_options() -> None:
    assert policy("model.name=mlp", "model.hidden=64").model == MlpConfig(hidden=64)
    with pytest.raises(ConfigError, match=r"model\.heads: unknown option"):
        policy("model.name=mlp", "model.heads=2")


def test_sandbox_networks_are_small_and_thinknet_options_need_a_thinknet() -> None:
    assert load_config(SandboxConfig).model == LoopNetConfig(
        dim=64, heads=4, enc_layers=2, loop_layers=1, iterations=1, moves_left=False
    )
    for override in ("selfplay.act=thinker", "thinking.wide=true", "thinking.branch=2", "targets.value=backup"):
        with pytest.raises(ConfigError, match="thinknet"):
            load_config(SandboxConfig, None, [override])
        load_config(SandboxConfig, None, [override, "model.name=thinknet"])


# Files.


def test_overrides_win_over_the_file(tmp_path: Path) -> None:
    file = tmp_path / "run.yaml"
    file.write_text(
        "data:\n  path: games.oxg\n  endgames: null\ntraining:\n  epochs: 3\n  batch_size: 256\n  amp: false\n"
    )
    config = load_config(PolicyConfig, file, ["training.epochs=7"])
    assert (config.training.epochs, config.training.batch_size, config.training.amp) == (7, 256, False)
    assert config.data.endgames is None


@pytest.mark.parametrize("text", ["- epochs\n", "epochs: 3\n", "training: [\n"])
def test_files_must_hold_sections(tmp_path: Path, text: str) -> None:
    file = tmp_path / "run.yaml"
    file.write_text(text)
    with pytest.raises(ConfigError):
        load_config(PolicyConfig, file, ["data.path=games.oxg"])


@pytest.mark.parametrize("describe", [False, True])
def test_printed_configs_read_back(tmp_path: Path, describe: bool) -> None:
    file = tmp_path / "config.yaml"
    for config in (
        policy("model.name=mlp", "training.lr=1e-4"),
        load_config(SandboxConfig, None, ["data.endgames=[KQvK]"]),
    ):
        file.write_text(to_yaml(config, describe=describe))
        assert load_config(type(config), file) == config


@pytest.mark.parametrize(
    ("folder", "cls"), [("policy", PolicyConfig), ("thinknet", ThinkNetTrainConfig), ("sandbox", SandboxConfig)]
)
def test_the_repos_configs_are_valid(folder: str, cls: type) -> None:
    files = sorted((ROOT / "configs" / folder).glob("*.yaml"))
    assert files
    for file in files:
        load_config(cls, file)


# Resuming.


def test_resume_restores_settings(run: dict) -> None:
    config = resume(run)
    assert (config.data.path, config.data.min_elo) == (Path("games.oxg"), 2000)
    assert (config.training.epochs, config.logging.every) == (5, 7)


def test_resume_options_override_saved(run: dict) -> None:
    config = resume(run, "training.epochs=20", "data.min_elo=2000", "model.iterations=8")
    assert (config.training.epochs, config.data.min_elo, config.logging.every) == (20, 2000, 7)
    assert config.model.iterations == 8


@pytest.mark.parametrize(
    "override",
    [
        "data.path=other.oxg",
        "data.endgames=end.oxg",
        "data.endgame_fraction=0.1",
        "data.min_elo=1500",
        "data.val_fraction=0.1",
        "training.batch_size=8",
        "training.seed=1",
        "training.warmup_steps=1",
        "training.lr=5e-5",  # the checkpoint's scheduler would ignore it
        "training.moves_left_weight=0.2",
        "model.moves_left=false",
        "model.dim=64",
        "model.heads=4",
        "model.enc_layers=1",
        "model.loop_layers=1",
        "model.name=mlp",
    ],
)
def test_resume_rejects_changing_the_data_split_schedule_and_network(run: dict, override: str) -> None:
    with pytest.raises(ConfigError, match="can't be changed"):
        resume(run, override)


def test_config_file_options_are_locked_on_resume(run: dict, tmp_path: Path) -> None:
    file = tmp_path / "run.yaml"
    file.write_text("data:\n  min_elo: 1500\n")
    with pytest.raises(ConfigError, match="can't be changed"):
        resume(run, file=file)
    file.write_text("training:\n  epochs: 20\n")
    assert resume(run, file=file).training.epochs == 20


# Starting from a trained network.


def test_init_from_takes_only_the_layer_sizes() -> None:
    run = saved("model.name=mlp", "model.hidden=64", "model.depth=3", "data.min_elo=2000", "training.epochs=5")
    config = policy("training.epochs=2", init_from=run)
    assert isinstance(config.model, MlpConfig) and (config.model.hidden, config.model.depth) == (64, 3)
    assert (config.training.epochs, config.data.min_elo) == (2, 1800)


def test_init_from_rejects_changing_layer_sizes(run: dict) -> None:
    for override in ("model.dim=64", "model.name=mlp"):
        with pytest.raises(ConfigError):
            policy(override, init_from=run)
    # Not sizes: a head can be added or dropped, and the looped block's weights are shared.
    config = policy("model.moves_left=false", "model.iterations=2", init_from=run)
    assert not config.model.moves_left and config.model.iterations == 2


def test_thinknet_starts_from_a_loopnet_or_a_thinknet() -> None:
    data = ["data.path=games.oxg"]
    loopnet = saved("model.dim=32", "model.heads=4")
    config = load_config(ThinkNetTrainConfig, None, [*data, "model.reader_layers=1"], init_from=loopnet)
    assert (config.model.dim, config.model.loop_layers) == (32, 2)
    assert (config.model.reader_layers, config.model.prior_iterations) == (1, 1)

    thinknet = config.model_dump(mode="json")
    again = load_config(ThinkNetTrainConfig, None, [*data, "model.lines=8"], init_from=thinknet)
    assert (again.model.reader_layers, again.model.lines) == (1, 8)
    with pytest.raises(ConfigError, match="reader_layers was 1"):
        load_config(ThinkNetTrainConfig, None, [*data, "model.reader_layers=2"], init_from=thinknet)
    # The LoopNet's looped block can be dropped, not resized; the prior then can't iterate it.
    no_loop = [*data, "model.loop_layers=0"]
    dropped = load_config(
        ThinkNetTrainConfig,
        None,
        [*no_loop, "model.prior_iterations=0", "model.reader_input=encoder"],
        init_from=loopnet,
    )
    assert (dropped.model.loop_layers, dropped.model.prior_iterations) == (0, 0)
    with pytest.raises(ConfigError, match="prior_iterations=0"):
        load_config(ThinkNetTrainConfig, None, no_loop, init_from=loopnet)
    with pytest.raises(ConfigError, match="loop_layers was 2"):
        load_config(ThinkNetTrainConfig, None, [*data, "model.loop_layers=1"], init_from=loopnet)
    with pytest.raises(ConfigError, match="loop_layers was 2"):
        load_config(ThinkNetTrainConfig, None, [*no_loop, "model.prior_iterations=0"], init_from=thinknet)
    # A ThinkNet keeps what its reader reads.
    kept = load_config(ThinkNetTrainConfig, None, data, init_from=dropped.model_dump(mode="json"))
    assert kept.model.reader_input == "encoder" and kept.model.prior_iterations == 0
    with pytest.raises(ConfigError, match="can't start a thinknet from a mlp"):
        load_config(ThinkNetTrainConfig, None, data, init_from=saved("model.name=mlp"))


# Checkpoints from before the sectioned configs.

OLD_LOOPNET = {
    "data": Path("output/otb.oxg"),
    "endgames": None,
    "min_elo": 2100,
    "epochs": 3,
    "model": "loopnet",
    "dim": 32,
    "heads": 4,
    "enc_layers": 1,
    "loop_layers": 1,
    "iterations": 2,
    "hidden": 1024,
    "val_every": 9,
    "init_from": Path("runs/best.pt"),
}


def test_old_runs_resume(tmp_path: Path) -> None:
    run = convert({**OLD_LOOPNET, "moves_left_weight": 0.2, "lr": 1e-4}, {})
    config = resume(run)
    assert config.data.path == Path("data/otb.oxg")  # output/ was renamed
    assert (config.data.min_elo, config.training.epochs, config.validation.every) == (2100, 3, 9)
    assert (config.training.lr, config.training.moves_left_weight, config.model.moves_left) == (1e-4, 0.2, True)


def test_old_runs_without_lr_or_moves_left_head_resume_without_them() -> None:
    run = convert(OLD_LOOPNET, {})
    config = resume(run)
    assert config.training.lr is None and not config.model.moves_left and config.training.moves_left_weight == 0
    with pytest.raises(ConfigError, match="can't be changed"):  # adding the head would change the network mid-run
        resume(run, "model.moves_left=true")


def test_the_first_runs_are_mlps_sized_by_their_weights() -> None:
    state = MLP(hidden=32, depth=3, value_hidden=16).state_dict()
    model = convert({}, state)["model"]
    assert model == {"name": "mlp", "hidden": 32, "depth": 3, "value_hidden": 16, "moves_left": False}
    with pytest.raises(ValueError, match="value head"):
        convert({}, {})


# The command line.


def test_learning_rate_defaults_to_the_networks() -> None:
    model = build_model(MlpConfig(hidden=8, depth=1))
    assert model.make_optimizer().param_groups[0]["lr"] == 1e-3
    assert model.make_optimizer(1e-4).param_groups[0]["lr"] == 1e-4


@pytest.mark.parametrize(
    "argv",
    [
        ["train", "policy", "--resume", "a.pt", "--init-from", "b.pt"],
        ["train", "thinknet", "data.path=games.oxg"],  # needs --init-from
        ["train", "sandbox", "--resume", "a.pt"],
        ["train", "policy"],
        ["train", "policy", "data.path=games.oxg", "training.epoch=1"],
    ],
)
def test_cli_errors(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2


@pytest.mark.parametrize("trainer", ["policy", "thinknet", "sandbox"])
def test_print_config_describes_every_option(trainer: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["train", trainer, "training.seed=5", "--print-config"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("  ")]
    assert lines and all(" # " in line for line in lines)
    assert any(line.startswith("  seed: 5 ") for line in lines)
