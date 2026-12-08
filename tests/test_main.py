from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from oxidenet.main import parse_args  # noqa: E402


@pytest.fixture
def ckpt(tmp_path: Path) -> Path:
    path = tmp_path / "run" / "last.pt"
    path.parent.mkdir()
    saved = vars(parse_args(["--data", "games.oxg", "--min-elo", "2000", "--epochs", "5", "--log-every", "7"]))
    torch.save({"args": saved}, path)
    return path


def test_resume_restores_settings(ckpt: Path) -> None:
    args = parse_args(["--resume", str(ckpt)])
    assert (args.data, args.min_elo, args.epochs, args.log_every) == (Path("games.oxg"), 2000, 5, 7)
    assert args.out is None and args.resume == ckpt


def test_resume_options_override_saved(ckpt: Path) -> None:
    args = parse_args(["--resume", str(ckpt), "--epochs", "20", "--min-elo", "2000", "--out", "elsewhere"])
    assert (args.epochs, args.min_elo, args.log_every, args.out) == (20, 2000, 7, Path("elsewhere"))


def test_resume_rejects_changing_the_split(ckpt: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--resume", str(ckpt), "--min-elo", "1500"])


def test_resume_rejects_changing_layer_sizes(ckpt: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--resume", str(ckpt), "--hidden", "2048"])


def test_init_from_takes_only_the_layer_sizes(tmp_path: Path) -> None:
    path = tmp_path / "best.pt"
    saved = vars(parse_args(["--model", "mlp", "--hidden", "64", "--depth", "3", "--min-elo", "2000", "--epochs", "5"]))
    torch.save({"args": saved}, path)
    args = parse_args(["--init-from", str(path), "--data", "endgames.oxg", "--epochs", "2"])
    assert (args.model, args.hidden, args.depth) == ("mlp", 64, 3)
    assert (args.data, args.epochs, args.min_elo, args.init_from) == (Path("endgames.oxg"), 2, 1800, path)


def test_init_from_rejects_changing_layer_sizes(ckpt: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--init-from", str(ckpt), "--hidden", "2048"])


def test_init_from_and_resume_dont_combine(ckpt: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--init-from", str(ckpt), "--resume", str(ckpt)])


def test_resume_ignores_the_runs_init_from(tmp_path: Path) -> None:
    path = tmp_path / "last.pt"
    saved = vars(parse_args([]))
    saved["init_from"] = tmp_path / "gone.pt"
    torch.save({"args": saved}, path)
    args = parse_args(["--resume", str(path)])
    assert args.init_from is None and args.resume == path


def test_resume_rejects_changing_the_endgame_mix(tmp_path: Path) -> None:
    path = tmp_path / "last.pt"
    torch.save({"args": vars(parse_args(["--endgames", "endgames.oxg", "--endgame-fraction", "0.05"]))}, path)
    args = parse_args(["--resume", str(path)])
    assert (args.endgames, args.endgame_fraction) == (Path("endgames.oxg"), 0.05)
    with pytest.raises(SystemExit):
        parse_args(["--resume", str(path), "--endgame-fraction", "0.1"])


def test_runs_from_before_the_moves_left_head_resume_without_it(tmp_path: Path) -> None:
    path = tmp_path / "last.pt"
    saved = vars(parse_args([]))
    del saved["moves_left_weight"]
    torch.save({"args": saved}, path)
    assert parse_args(["--resume", str(path)]).moves_left_weight == 0.0
    with pytest.raises(SystemExit):  # adding the head would change the network mid-run
        parse_args(["--resume", str(path), "--moves-left-weight", "0.1"])
    assert parse_args([]).moves_left_weight > 0  # new runs have the head


def test_config_file_sets_options(tmp_path: Path) -> None:
    config = tmp_path / "run.yaml"
    config.write_text("data: games.oxg\nbatch-size: 256\nmin_elo: 2000\namp: false\nendgames: null\n")
    args = parse_args(["--config", str(config)])
    assert (args.data, args.batch_size, args.min_elo, args.amp) == (Path("games.oxg"), 256, 2000, False)
    assert args.endgames is None and args.epochs == 10 and args.config == config


def test_command_line_overrides_config_file(tmp_path: Path) -> None:
    config = tmp_path / "run.yaml"
    config.write_text("epochs: 3\nbatch-size: 256\n")
    args = parse_args(["--epochs", "7", "--config", str(config)])
    assert (args.epochs, args.batch_size) == (7, 256)


@pytest.mark.parametrize("text", ["epoch: 3\n", "epochs: three\n", "amp: 1\n", "- epochs\n", "epochs: [1, 2]\n"])
def test_config_file_rejects_bad_options(tmp_path: Path, text: str) -> None:
    config = tmp_path / "run.yaml"
    config.write_text(text)
    with pytest.raises(SystemExit):
        parse_args(["--config", str(config)])


def test_config_file_options_are_locked_on_resume(ckpt: Path, tmp_path: Path) -> None:
    config = tmp_path / "run.yaml"
    config.write_text("min-elo: 1500\n")
    with pytest.raises(SystemExit):
        parse_args(["--resume", str(ckpt), "--config", str(config)])
    config.write_text("epochs: 20\n")
    assert parse_args(["--resume", str(ckpt), "--config", str(config)]).epochs == 20


def test_lr_defaults_to_the_models_and_is_locked_on_resume(tmp_path: Path) -> None:
    from oxidenet.models import build_model

    args = parse_args([])
    assert args.lr is None
    model = build_model(vars(parse_args(["--model", "mlp", "--hidden", "8", "--depth", "1"])))
    assert model.getOptimizer().param_groups[0]["lr"] == 1e-3
    assert model.getOptimizer(1e-4).param_groups[0]["lr"] == 1e-4
    with pytest.raises(SystemExit):
        parse_args(["--lr", "0"])

    path = tmp_path / "last.pt"
    torch.save({"args": vars(parse_args(["--lr", "1e-4"]))}, path)
    assert parse_args(["--resume", str(path)]).lr == 1e-4
    with pytest.raises(SystemExit):  # the checkpoint's scheduler would ignore it
        parse_args(["--resume", str(path), "--lr", "5e-5"])


def test_runs_from_before_lr_resume_with_the_models_default(tmp_path: Path) -> None:
    path = tmp_path / "last.pt"
    saved = vars(parse_args([]))
    del saved["lr"]
    torch.save({"args": saved}, path)
    assert parse_args(["--resume", str(path)]).lr is None
