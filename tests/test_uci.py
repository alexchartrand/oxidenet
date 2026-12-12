import io
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from oxidenet.checkpoint import load_model, read_checkpoint
from oxidenet.config import ThinkNetConfig, parse_model_config
from oxidenet.config.legacy import convert
from oxidenet.engine import Engine, ThinkOptions, centipawns
from oxidenet.engine.uci import parse_position, uci_loop
from oxidenet.game import POLICY_SIZE, STARTING_FEN, Game
from oxidenet.models import LOSS, MLP, WIN, build_model, thinknet_from_loopnet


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
    """A network that always prefers `move` (in the position it is given) and has a fixed value.
    With `moves_left` {move: predicted plies to mate}, it has a moves-left head (other moves: 50)
    and the policy logits of `logits` {move: logit} (others 0) instead."""

    def __init__(
        self,
        game: Game,
        move: str,
        outcome: int,
        moves_left: dict[str, float] | None = None,
        logits: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        index = dict(zip(game.legal_moves(), game.legal_move_indices()))
        self.policy = torch.zeros(1, POLICY_SIZE)
        for m, logit in (logits or {move: 10.0}).items():
            self.policy[0, index[m]] = logit
        self.value = torch.zeros(1, 3)
        self.value[0, outcome] = 10.0
        self.moves_left = None
        if moves_left is not None:
            self.moves_left = torch.full((1, POLICY_SIZE), math.log1p(50.0))
            for m, plies in moves_left.items():
                self.moves_left[0, index[m]] = math.log1p(plies)

    def forward(
        self, x: torch.Tensor, legal: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        return self.policy, self.value, self.moves_left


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
    engine.check_moves = lambda ms, game=None: (None, [False] * len(ms), [True] * len(ms))  # type: ignore[method-assign]
    assert engine.think()[0] == "a2a3"


@pytest.mark.parametrize(
    "outcome, logit_b1b8, expected",
    [
        (WIN, 0.0, "b1b8"),  # winning, near-tie: the predicted mate in one ply wins
        (WIN, -5.0, "a2a7"),  # winning, but b1b8 is far below the top move: the policy decides
        (LOSS, 0.0, "a2a7"),  # not winning: the policy decides
    ],
)
def test_moves_left_breaks_near_ties_when_winning(outcome: int, logit_b1b8: float, expected: str) -> None:
    engine = Engine(torch.nn.Identity())
    engine.set_position("6k1/8/8/8/8/8/R7/1R4K1 w - - 0 1", [])
    # a2a7 is the policy's top move; b1b8 mates, but take the mate-in-one rule out of the picture.
    engine.check_moves = lambda ms, game=None: (None, [False] * len(ms), [False] * len(ms))  # type: ignore[method-assign]
    engine.model = FixedNet(
        engine.game, "a2a7", outcome, moves_left={"a2a7": 6, "b1b8": 0}, logits={"a2a7": 0.3, "b1b8": logit_b1b8}
    )
    assert engine.think()[0] == expected


def loopnet_checkpoint(path: Path) -> Path:
    """In the flat format of the runs from before the sectioned configs."""
    torch.manual_seed(0)
    args = {
        "model": "loopnet",
        "dim": 32,
        "heads": 4,
        "enc_layers": 1,
        "loop_layers": 1,
        "iterations": 2,
        "moves_left_weight": 0.1,
    }
    model = build_model(parse_model_config(convert(args, {})["model"]))
    for p in model.parameters():  # spread the logits so that the move choice isn't a near-tie
        torch.nn.init.normal_(p, std=0.2) if p.dim() > 1 else None
    torch.save({"model": model.state_dict(), "args": args}, path)
    return path


FENS = [
    STARTING_FEN,
    "4r1k1/2p1qpp1/3p4/1p1P2PQ/1P5b/3R3P/2PBr3/5RK1 b - - 6 26",
    "3r1rk1/Q3qppp/8/1ppb4/2Pn1B1n/2N3P1/PP3P2/R2R1K2 w - - 0 21",
    "r3r1k1/1Q3ppp/8/pP6/2q5/7P/3R2P1/5R1K w - - 0 30",
]


def test_fresh_reader_plays_as_the_loopnet(tmp_path: Path) -> None:
    from oxidenet.models import ThinkNet

    path = loopnet_checkpoint(tmp_path / "loopnet.pt")
    loopnet = Engine(load_model(path), moves_left_margin=0)
    thinknet = load_model(path, fresh_reader=True)
    assert isinstance(thinknet, ThinkNet)
    games = [Game(f) for f in FENS]
    prior = loopnet.evaluate(games)
    for options in (ThinkOptions(), ThinkOptions(lines=2, depth=3, branch=2, wide=True), ThinkOptions(memory="none")):
        final = Engine(thinknet, think_options=options).evaluate(games)
        for (a, *_), (b, *_) in zip(prior, final):
            torch.testing.assert_close(a.float(), b.float(), rtol=1e-4, atol=1e-4)
    assert [m for m, _ in loopnet.choose(games)] == [m for m, _ in Engine(thinknet).choose(games)]
    with pytest.raises(ValueError):
        load_model(_mlp_checkpoint(tmp_path), fresh_reader=True)


def _mlp_checkpoint(tmp_path: Path) -> Path:
    path = tmp_path / "mlp.pt"
    torch.save({"model": MLP(hidden=32, depth=1).state_dict(), "args": {}}, path)
    return path


def test_thinknet_engine_and_options(tmp_path: Path) -> None:
    ckpt, _ = read_checkpoint(loopnet_checkpoint(tmp_path / "loopnet.pt"))
    config = ThinkNetConfig(dim=32, heads=4, enc_layers=1, loop_layers=1, prior_iterations=1, lines=2, line_depth=2)
    model = thinknet_from_loopnet(config, ckpt["model"])
    torch.nn.init.normal_(model.reader_move[1].weight)  # a reader that changes the policy
    path = tmp_path / "thinknet.pt"
    torch.save({"model": model.state_dict(), "config": {"model": config.model_dump()}}, path)
    loaded = load_model(path)
    torch.testing.assert_close(loaded.reader_move[1].weight, model.reader_move[1].weight)

    engine = Engine(loaded, think_options=ThinkOptions(branch=2, wide=True))
    lines = run(
        engine,
        "uci",
        "setoption name Lines value 3",
        "setoption name Wide value false",
        "position fen " + FENS[1],
        "go",
    )
    assert "option name Lines type spin default 2 min 0 max 64" in lines
    assert "option name Wide type check default true" in lines
    assert engine.think_options.lines == 3 and not engine.think_options.wide
    move = lines[-1].split()[1]
    assert move in Game(FENS[1]).legal_moves()
    moves = [m for m, _ in engine.choose([Game(f) for f in FENS])]
    assert all(m in Game(f).legal_moves() for m, f in zip(moves, FENS))
