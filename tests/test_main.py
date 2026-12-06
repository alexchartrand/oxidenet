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
