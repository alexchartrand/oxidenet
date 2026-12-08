import io
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from oxidenet.game import POLICY_SIZE, STARTING_FEN, Game  # noqa: E402
from oxidenet.models import LOSS, MLP, WIN  # noqa: E402
from oxidenet.uci import Engine, centipawns, load_model, parse_position, uci_loop  # noqa: E402


def run(engine: Engine, *commands: str) -> list[str]:
    out = io.StringIO()
    uci_loop(engine, io.StringIO("\n".join(commands) + "\n"), out)
    return out.getvalue().splitlines()


@pytest.fixture
def engine() -> Engine:
    torch.manual_seed(0)
    return Engine(MLP(hidden=32, depth=1).eval())


def test_parse_position() -> None:
    assert parse_position(["startpos"]) == (STARTING_FEN, [])
    assert parse_position(["startpos", "moves", "e2e4", "e7e5"]) == (STARTING_FEN, ["e2e4", "e7e5"])
    fen = "8/8/8/8/8/8/k7/7K w - - 0 1"
    assert parse_position(["fen", *fen.split(), "moves", "h1g1"]) == (fen, ["h1g1"])


def test_handshake(engine: Engine) -> None:
    out = run(engine, "uci", "isready", "quit")
    assert out[-2:] == ["uciok", "readyok"]


def test_go_plays_a_legal_move(engine: Engine) -> None:
    out = run(engine, "position startpos moves e2e4 e7e5", "go wtime 1000 btime 1000")
    move = out[-1].removeprefix("bestmove ")
    info = out[-2].split()
    assert info[:4] == ["info", "depth", "1", "score"] and info[4] == "cp" and info[-1] == move
    game = Game()
    game.make_move("e2e4")
    game.make_move("e7e5")
    assert move in game.legal_moves()


def test_temperature_samples_legal_moves(engine: Engine) -> None:
    run(engine, "setoption name Temperature value 2")
    assert engine.temperature == 2.0
    legal = Game().legal_moves()
    assert all(engine.think()[0] in legal for _ in range(20))


def test_no_legal_move(engine: Engine) -> None:
    # Fool's mate: white is checkmated.
    out = run(engine, "position startpos moves f2f3 e7e5 g2g4 d8h4", "go")
    assert out == ["bestmove 0000"]


def test_plays_mate_in_one(engine: Engine) -> None:
    # Back-rank mate: Ra8#.
    out = run(engine, "position fen 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "go")
    assert out == ["info depth 1 score mate 1 pv a1a8", "bestmove a1a8"]


def test_avoids_stalemate(engine: Engine) -> None:
    # Black's king alone on a8: Qc7, for one, leaves it no move.
    fen = "k7/8/1Q6/8/8/8/8/7K w - - 0 1"
    engine.set_position(fen, [])
    engine.temperature = 5.0
    _, stalemates, _ = engine.check_moves(engine.game.legal_moves())
    assert any(stalemates)
    for _ in range(50):
        move, _ = engine.think()
        game = Game(fen)
        game.make_move(move)
        assert not game.is_stalemate()


def test_load_model_reads_layer_sizes(tmp_path: Path) -> None:
    model = MLP(hidden=64, depth=3)
    path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict()}, path)
    loaded = load_model(path)
    assert [m.out_features for m in loaded.trunk if isinstance(m, torch.nn.Linear)] == [64, 64, 64]


def test_load_model_rejects_policy_only_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "old.pt"
    torch.save({"model": {"net.1.weight": torch.zeros(1)}}, path)
    with pytest.raises(ValueError, match="value head"):
        load_model(path)


def test_centipawns() -> None:
    assert centipawns(0.0) == 0
    assert centipawns(0.5) == -centipawns(-0.5) > 100
    assert centipawns(1.0) > centipawns(0.9) > 1000


class FixedNet(torch.nn.Module):
    """A network that always prefers `move` (in the position it is given) and has a fixed value."""

    def __init__(self, game: Game, move: str, outcome: int) -> None:
        super().__init__()
        self.policy = torch.zeros(1, POLICY_SIZE)
        self.policy[0, game.legal_move_indices()[game.legal_moves().index(move)]] = 10.0
        self.value = torch.zeros(1, 3)
        self.value[0, outcome] = 10.0

    def forward(self, x: torch.Tensor, legal: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        return self.policy, self.value


# KRRK: white shuffled a rook a2-a3-a2 while black's king went g8-h8-g8, so a2a3 now repeats.
KRRK = "6k1/8/8/8/8/8/R7/1R4K1 w - - 0 1"
CYCLE = ["a2a3", "g8h8", "a3a2", "h8g8"]


@pytest.mark.parametrize("outcome, expected_repeat", [(WIN, False), (LOSS, True)])
def test_avoids_repetition_when_winning(outcome: int, expected_repeat: bool) -> None:
    engine = Engine(torch.nn.Identity())
    engine.set_position(KRRK, CYCLE)
    engine.model = FixedNet(engine.game, "a2a3", outcome)
    _, _, repeats = engine.check_moves(engine.game.legal_moves())
    assert repeats[engine.game.legal_moves().index("a2a3")]
    move, _ = engine.think()
    assert (move == "a2a3") == expected_repeat
    engine.game.make_move(move)
    assert (engine.game.repetition_count() > 0) == expected_repeat


def test_repeats_when_every_move_does() -> None:
    # Pretend every move repeats: the filter then lets the policy's choice through.
    engine = Engine(torch.nn.Identity())
    engine.set_position(KRRK, CYCLE)
    engine.model = FixedNet(engine.game, "a2a3", WIN)
    engine.check_moves = lambda ms: (None, [False] * len(ms), [True] * len(ms))  # type: ignore[method-assign]
    assert engine.think()[0] == "a2a3"
