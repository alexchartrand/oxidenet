import io
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from test_data import FOOLS_MATE, _write_oxg

from oxidenet.checkpoint import load_model
from oxidenet.config import PolicyConfig, load_config
from oxidenet.data import OxgDataset
from oxidenet.engine import Engine
from oxidenet.engine.uci import uci_loop
from oxidenet.game import NUM_PLANES, POLICY_SIZE, Game
from oxidenet.models import LoopNet, build_model
from oxidenet.models.loopnet import move_tables, pad_legal
from oxidenet.training import Trainer, compute_losses

# Promotions (with captures) for both sides: white b7 takes a8 / c8 or pushes, black g2 takes h1 or pushes.
PROMOTIONS = "r1n1k3/1P6/8/8/8/8/6p1/4K2R {} K - 0 1"
# 218 legal moves, the most any legal position has.
MANY_MOVES = "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1"


def small_net(iterations: int = 3, moves_left: bool = True) -> LoopNet:
    return LoopNet(dim=32, heads=4, enc_layers=1, loop_layers=1, iterations=iterations, moves_left=moves_left)


def inputs(*fens: str) -> tuple[torch.Tensor, torch.Tensor]:
    games = [Game(fen) for fen in fens]
    x = torch.stack([torch.from_numpy(g.encode()).float() for g in games])
    legal = torch.stack([torch.from_numpy(g.legal_mask()) for g in games])
    return x, legal


@pytest.mark.parametrize("side", ["w", "b"])
def test_move_tables_match_policy_indices(side: str) -> None:
    frm, to, promo = move_tables()
    game = Game(PROMOTIONS.format(side))

    def relative(name: str) -> int:
        sq = (ord(name[0]) - ord("a")) + 8 * (int(name[1]) - 1)
        return sq if side == "w" else sq ^ 56

    seen = set()
    for move, i in zip(game.legal_moves(), game.legal_move_indices()):
        assert (int(frm[i]), int(to[i])) == (relative(move[:2]), relative(move[2:4])), move
        assert int(promo[i]) == {"": 0, "q": 0, "n": 1, "b": 2, "r": 3}[move[4:]], move
        seen.add(move[4:])
    assert seen >= {"q", "n", "b", "r"}


def test_eval_output_is_finite_exactly_on_legal_moves() -> None:
    torch.manual_seed(0)
    x, legal = inputs(PROMOTIONS.format("w"), PROMOTIONS.format("b"), Game().fen())
    policy, value, moves_left = small_net().eval()(x, legal)
    assert policy.shape == (3, POLICY_SIZE) and value.shape == (3, 3) and moves_left.shape == (3, POLICY_SIZE)
    assert torch.equal(torch.isfinite(policy), legal)
    assert (moves_left[~legal] == 0).all()
    assert small_net(moves_left=False).eval()(x, legal)[2] is None


def test_training_returns_every_iteration() -> None:
    torch.manual_seed(0)
    x, legal = inputs(Game().fen(), PROMOTIONS.format("w"))
    net = small_net(iterations=3).train()
    sizes = set()
    for _ in range(20):
        policy, value, moves_left = net(x, legal)
        assert policy.shape[1:] == (2, POLICY_SIZE) and value.shape[1:] == (2, 3)
        assert policy.shape[0] == value.shape[0] == moves_left.shape[0]
        sizes.add(policy.shape[0])
    assert sizes == {2, 3, 4}  # iterations 0..T for T in 1..3


@pytest.mark.parametrize("iterations", [0, 2, 9])
def test_padding_does_not_change_the_output(iterations: int) -> None:
    # The start position has 20 moves, the promotion position more: the start position's
    # move tokens are padded when batched with it.
    torch.manual_seed(0)
    net = small_net().eval()
    x, legal = inputs(Game().fen(), PROMOTIONS.format("w"))
    batched = net(x, legal, iterations)
    alone = net(x[:1], legal[:1], iterations)
    for b, a in zip(batched, alone):
        torch.testing.assert_close(b[:1], a, rtol=1e-4, atol=1e-5)


def test_many_legal_moves_in_a_batch() -> None:
    # Above 65 moves, an unsorted topk on CPU doesn't put the legal moves first.
    torch.manual_seed(0)
    x, legal = inputs(Game().fen(), MANY_MOVES, PROMOTIONS.format("w"), PROMOTIONS.format("b"))
    assert legal.sum(1).tolist()[:2] == [20, 218]
    idx, pad = pad_legal(legal)
    assert torch.equal(legal.gather(1, idx), ~pad)

    net = small_net().eval()
    policy, value, moves_left = net(x, legal)
    assert torch.equal(torch.isfinite(policy), legal)
    for i in range(len(x)):
        alone = net(x[i : i + 1], legal[i : i + 1])
        for b, a in zip((policy, value, moves_left), alone):
            torch.testing.assert_close(b[i : i + 1], a, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("training", [False, True])
def test_chunked_refinement_matches_a_single_chunk(training: bool) -> None:
    # Positions with different move counts, not in move-count order, so sorting reorders them.
    fens = [
        PROMOTIONS.format("w"),
        Game().fen(),
        "8/8/8/4k3/8/8/8/4K3 w - - 0 1",  # kings only: 5 moves
        PROMOTIONS.format("b"),
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    ]
    x, legal = inputs(*fens)
    torch.manual_seed(0)
    net = small_net().train(training)
    net.min_chunk_size = 1
    outputs = {}
    for chunks in (1, 3):
        net.loop_chunks = chunks
        torch.manual_seed(1)  # same random iteration count in training mode
        outputs[chunks] = net(x, legal)
    for single, chunked in zip(outputs[1], outputs[3]):
        assert single.shape == chunked.shape
        torch.testing.assert_close(chunked, single, rtol=1e-4, atol=1e-5)


def test_deep_supervision_loss_and_backward() -> None:
    torch.manual_seed(0)
    x, legal = inputs(Game().fen(), PROMOTIONS.format("b"), PROMOTIONS.format("w"))
    batch = {
        "planes": x.to(torch.uint8),
        "legal": legal,
        "policy": legal.float().argmax(1),
        "value": torch.tensor([1, 0, -1], dtype=torch.int8),
        "mate_plies": torch.tensor([3, 0, 1], dtype=torch.int32),
    }
    net = small_net().train()
    losses = compute_losses(net, batch, torch.device("cpu"), moves_left_weight=0.1)
    assert losses.policy_logits.shape == (3, POLICY_SIZE) and math.isfinite(losses.total.item())
    assert losses.moves_left.item() > 0
    losses.total.backward()
    assert all(p.grad is not None for p in net.parameters())


def test_train_and_play(tmp_path: Path) -> None:
    data = tmp_path / "games.oxg"
    _write_oxg(data, [(FOOLS_MATE, 1500, 2)])
    torch.manual_seed(0)
    sizes = ["model.dim=32", "model.heads=4", "model.enc_layers=1", "model.loop_layers=1", "model.iterations=2"]
    options = ["training.epochs=2", "training.warmup_steps=1", "logging.every=1000", "model.moves_left=false"]
    config = load_config(PolicyConfig, None, [f"data.path={data}", *sizes, *options])
    model = build_model(config.model)
    ds = OxgDataset(data, batch_size=2)
    trainer = Trainer(model, model.make_optimizer(), ds, ds, tmp_path / "run", torch.device("cpu"), config)
    assert math.isfinite(trainer.fit())

    engine = Engine(load_model(tmp_path / "run" / "last.pt"))
    assert isinstance(engine.model, LoopNet) and not engine.model.training
    out = io.StringIO()
    commands = ["uci", "setoption name Iterations value 7", "position startpos moves e2e4", "go"]
    uci_loop(engine, io.StringIO("\n".join(commands) + "\n"), out)
    lines = out.getvalue().splitlines()
    assert "option name Iterations type spin default 1 min 0 max 64" in lines
    assert engine.model.iterations == 7
    game = Game()
    game.make_move("e2e4")
    assert lines[-1].removeprefix("bestmove ") in game.legal_moves()


def test_parameter_count_of_the_default_net() -> None:
    n = sum(p.numel() for p in LoopNet().parameters())
    assert 3e6 < n < 10e6  # step 1 of the plan: ~5-10M
    assert NUM_PLANES == 18
