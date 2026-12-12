import json
import random
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oxidenet._core import Tablebase
from oxidenet.game import Game
from oxidenet.models import LoopNet
from oxidenet.sandbox.evaluate import mate_test, value_metrics
from oxidenet.sandbox.positions import exact_value, random_positions
from oxidenet.sandbox.selfplay import play_games
from oxidenet.sandbox.train import losses, main
from oxidenet.thinking.expand import MAX_MOVES, expand
from oxidenet.thinking.samples import ReplayBuffer, make_samples
from oxidenet.thinking.targets import lambda_returns, nstep_returns, policy_targets

GAMMA = 0.9
MATE_IN_ONE = "k7/8/1K6/8/8/8/7Q/8 w - - 0 1"  # Qh8#


@pytest.fixture(scope="module")
def tb() -> Tablebase:
    tb = Tablebase()
    tb.build("KQvK")
    tb.build("KRvK")
    return tb


def tiny_net() -> LoopNet:
    torch.manual_seed(0)
    return LoopNet(dim=16, heads=2, enc_layers=1, loop_layers=1, iterations=1).eval()


def test_exact_value() -> None:
    assert exact_value(None, GAMMA) == 0
    assert exact_value(0, GAMMA) == -1
    assert exact_value(1, GAMMA) == pytest.approx(GAMMA)
    assert exact_value(-2, GAMMA) == pytest.approx(-(GAMMA**2))


def test_random_positions_are_won_by_the_attacker(tb: Tablebase) -> None:
    rng = random.Random(0)
    for fen, dtm in random_positions(tb, "KRvK", 50, rng):
        assert tb.probe_dtm(fen) == dtm and dtm != 0
        game = Game(fen)
        attacker_white = game.bitboard("R") != 0
        assert (dtm > 0) == (game.turn == attacker_white)
    for fen, dtm in random_positions(tb, "KQvK", 20, rng, attacker_to_move=True):
        assert dtm > 0


def test_lambda_and_nstep_returns() -> None:
    values = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    # The side to move at s_3 is mated: exact -1.
    td0 = lambda_returns(values, -1.0, GAMMA, 0.0)
    np.testing.assert_allclose(td0, [-GAMMA * -0.2, -GAMMA * 0.3, GAMMA], rtol=1e-6)
    mc = lambda_returns(values, -1.0, GAMMA, 1.0)
    np.testing.assert_allclose(mc, [GAMMA**3, -(GAMMA**2), GAMMA], rtol=1e-6)
    np.testing.assert_allclose(nstep_returns(values, -1.0, GAMMA, 1), td0, rtol=1e-6)
    np.testing.assert_allclose(nstep_returns(values, -1.0, GAMMA, 10), mc, rtol=1e-6)
    np.testing.assert_allclose(nstep_returns(values, -1.0, GAMMA, 2), [GAMMA**2 * 0.3, -(GAMMA**2), GAMMA], rtol=1e-6)


def test_policy_targets() -> None:
    p = policy_targets(np.array([1.0, 0.0, 0.0], dtype=np.float32), tau=0.1)
    assert p.sum() == pytest.approx(1) and p[0] > 0.99


def test_expand_finds_the_mate_exactly() -> None:
    game = Game(MATE_IN_ONE)
    (e,) = expand(tiny_net(), [game], GAMMA, repetition=2)
    assert game.fen() == MATE_IN_ONE  # unchanged
    best = e.moves[int(np.argmax(e.q))]
    assert best == "h2h8" and e.q.max() == pytest.approx(GAMMA)
    assert e.terminal[e.moves.index("h2h8")]
    assert np.all(np.abs(e.q) <= GAMMA + 1e-6)


def test_play_games_and_samples(tb: Tablebase) -> None:
    rng = random.Random(0)
    starts = [("KQvK", fen) for fen, _ in random_positions(tb, "KQvK", 6, rng)] + [("KQvK", MATE_IN_ONE)]
    trajs = play_games(tiny_net(), starts, gamma=GAMMA, act="lookahead", temperature=0, max_plies=20, rng=rng)
    assert len(trajs) == len(starts)
    for t in trajs:
        assert 1 <= len(t.positions) <= 20 and t.result in ("mate", "draw", "truncated")
        assert t.terminal == (t.result != "truncated")
    # Greedy 1-ply lookahead always sees a mate in one.
    assert trajs[-1].result == "mate" and len(trajs[-1].positions) == 1 and trajs[-1].end_value == -1

    samples = make_samples(trajs, gamma=GAMMA, value_target="td", lam=0.5)
    n = sum(len(t.positions) for t in trajs)
    assert len(samples) == n and samples.slots.shape == (n, MAX_MOVES)
    np.testing.assert_allclose(samples.policy.sum(1), 1, rtol=1e-5)
    assert np.all(samples.policy[samples.slots < 0] == 0)
    assert samples.value[-1] == pytest.approx(GAMMA)  # the mate in one, exact
    assert np.all(samples.behavior_prob == 1)  # temperature 0
    played = samples.slots[np.arange(n), samples.move]
    assert np.all(played >= 0)
    last = trajs[-1].positions[0]
    assert samples.advantage[-1] == pytest.approx(GAMMA - last.value)  # q(mate) - V(s)

    buffer = ReplayBuffer(generations=2)
    for gen in range(3):
        buffer.add(gen, samples)
    assert len(buffer) == 2 * n
    batch = buffer.sample(8, np.random.default_rng(0))
    model = tiny_net().train()
    p_loss, v_loss = losses(model, batch, "cpu")
    (p_loss + v_loss).backward()
    assert torch.isfinite(p_loss) and torch.isfinite(v_loss)

    model.zero_grad()
    p_loss, _ = losses(model, batch, "cpu", policy_loss="pg", entropy_weight=0.01)
    p_loss.backward()
    assert torch.isfinite(p_loss)
    assert all(torch.isfinite(q.grad).all() for q in model.parameters() if q.grad is not None)


def test_policy_gradient_raises_moves_with_positive_advantage() -> None:
    torch.manual_seed(0)
    model = tiny_net()
    trajs = play_games(
        model, [("KQvK", MATE_IN_ONE)] * 2, gamma=GAMMA, act="prior", temperature=1.0, max_plies=1, rng=random.Random(0)
    )
    samples = make_samples(trajs, gamma=GAMMA)
    buffer = ReplayBuffer(generations=1)
    buffer.add(0, samples)
    batch = buffer.sample(1, np.random.default_rng(0))
    batch["advantage"] = torch.tensor([1.0])
    batch["behavior_prob"] = torch.tensor([1.0])  # importance weight pi(move), below the clip

    def logp_move() -> float:
        with torch.no_grad():
            from oxidenet.thinking.expand import net_outputs

            logits, _ = net_outputs(model.eval(), batch["planes"].float(), batch["slots"])
            return torch.log_softmax(logits, -1)[0, batch["move"][0]].item()

    before = logp_move()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    p_loss, _ = losses(model.train(), batch, "cpu", policy_loss="pg")
    opt.zero_grad()
    p_loss.backward()
    opt.step()
    assert logp_move() > before


def test_mate_test_with_a_perfect_attacker(tb: Tablebase) -> None:
    positions = [("KRvK", f, d) for f, d in random_positions(tb, "KRvK", 5, random.Random(1), attacker_to_move=True)]
    perfect = lambda games: [tb.best_moves(g.fen())[0] for g in games]
    result = mate_test(perfect, tb, positions)
    assert result["mate_rate"] == 1 and result["excess_plies"] == 0 and result["KRvK/mate_rate"] == 1


def test_value_metrics_keys(tb: Tablebase) -> None:
    positions = [("KQvK", f, d) for f, d in random_positions(tb, "KQvK", 10, random.Random(2))]
    out = value_metrics(tiny_net(), positions, GAMMA)
    assert 0 <= out["value_sign_acc"] <= 1 and "KQvK/value_corr_win" in out


def test_main_runs_a_generation(tmp_path) -> None:
    tables = Path("data/tablebases")
    if not (tables / "KQvK.dtm").exists():
        pytest.skip("no tablebases in data/tablebases (tools/dtm-build)")
    main(
        [
            "--tablebases",
            str(tables),
            "--endgames",
            "KQvK",
            "--out",
            str(tmp_path),
            "--generations",
            "1",
            "--games",
            "4",
            "--max-plies",
            "10",
            "--train-steps",
            "2",
            "--batch-size",
            "8",
            "--dim",
            "16",
            "--heads",
            "2",
            "--enc-layers",
            "1",
            "--eval-value",
            "5",
            "--eval-mate",
            "2",
            "--eval-max-plies",
            "6",
        ]
    )
    row = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert row["generation"] == 1 and "policy/mate_rate" in row and "value_corr_win" in row
    assert (tmp_path / "gen-001.pt").exists()
