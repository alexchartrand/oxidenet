import json
import random
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oxidenet._core import Tablebase
from oxidenet.checkpoint import load_model
from oxidenet.cli import main
from oxidenet.game import Game
from oxidenet.models import LoopNet, ThinkNet
from oxidenet.models.thinknet import DRAWN, NONE, ROOT_WINS
from oxidenet.sandbox.positions import random_positions
from oxidenet.sandbox.selfplay import play_games
from oxidenet.sandbox.train import thinker_losses
from oxidenet.thinking.expand import MAX_MOVES, dense_legal, legal_slots
from oxidenet.thinking.lines import play_lines, think
from oxidenet.thinking.samples import ReplayBuffer, make_samples

GAMMA = 0.9
MATE_IN_ONE = "k7/8/1K6/8/8/8/7Q/8 w - - 0 1"  # Qh8#


def tiny_thinknet(lines: int = 3, depth: int = 3) -> ThinkNet:
    torch.manual_seed(0)
    return ThinkNet(dim=16, heads=2, enc_layers=1, reader_layers=1, lines=lines, depth=depth).eval()


def roots(fens: list[str]) -> tuple[torch.Tensor, torch.Tensor, list[Game]]:
    games = [Game(f) for f in fens]
    planes = torch.from_numpy(np.stack([g.encode() for g in games])).float()
    legal = dense_legal(torch.from_numpy(np.stack([legal_slots(g) for g in games])))
    return planes, legal, games


FENS = [MATE_IN_ONE, "8/8/8/4k3/8/8/2R5/K7 w - - 0 1", "8/8/8/4k3/8/8/2R5/K7 b - - 0 1"]


@pytest.mark.parametrize("iterations", [0, 2])
def test_prior_is_loopnet(iterations: int) -> None:
    torch.manual_seed(1)
    loop = LoopNet(dim=16, heads=2, enc_layers=1, loop_layers=1, iterations=1).eval()
    model = ThinkNet(dim=16, heads=2, enc_layers=1, reader_layers=1, loop_layers=1, prior_iterations=iterations)
    model.load_base(loop.state_dict())
    x, legal, _ = roots(FENS)
    with torch.no_grad():
        want_p, want_v, _ = loop(x, legal, iterations=iterations)
        got_p, got_v, _ = model.eval()(x, legal)
    torch.testing.assert_close(got_p, want_p)
    torch.testing.assert_close(got_v, want_v)


def test_prior_with_many_legal_moves_in_a_batch() -> None:
    model = tiny_thinknet()
    x, legal, games = roots([*FENS, "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1"])
    assert len(games[-1].legal_moves()) == 218
    with torch.no_grad():
        policy, value, _ = model(x, legal)
        assert torch.equal(torch.isfinite(policy), legal)
        for i in range(len(x)):
            alone_p, alone_v, _ = model(x[i : i + 1], legal[i : i + 1])
            torch.testing.assert_close(policy[i : i + 1], alone_p, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(value[i : i + 1], alone_v, rtol=1e-4, atol=1e-5)


def test_play_lines_follow_the_rules() -> None:
    model = tiny_thinknet()
    _, _, games = roots([MATE_IN_ONE])
    n_moves = len(games[0].legal_moves())
    lines = play_lines(model, games, lines=n_moves + 2, depth=3)
    assert games[0].fen() == MATE_IN_ONE and games[0].ply == 0  # unchanged
    assert (lines.root_move[0] >= 0).sum() == n_moves  # one line per legal move, the rest empty
    assert not lines.valid[0, n_moves:].any()
    slots = list(legal_slots(games[0])[:n_moves])
    mate = slots[games[0].legal_moves().index("h2h8")]
    (i,) = np.nonzero(lines.root_move[0] == mate)[0]
    assert lines.valid[0, i].tolist() == [True, False, False]  # the line stops at the mate
    assert lines.result[0, i, 0] == ROOT_WINS and lines.value[0, i, 0] == -1  # the side to move is mated
    after = Game(MATE_IN_ONE)
    after.make_move("h2h8")
    np.testing.assert_array_equal(lines.planes[0, i, 0], after.encode())
    # Lines that go on are valid at every ply; results only mark ends.
    full = lines.valid[0, :n_moves].all(1)
    assert np.all(lines.result[0, :n_moves][full][:, :2] == NONE)


def test_play_lines_detect_repetition() -> None:
    # Two kings shuffling: after Kb1 Kb7 Ka1 the position repeats... only with history, so play it.
    game = Game("8/k7/8/8/8/8/8/K6R w - - 0 1")
    for move in ("a1b1", "a7b7", "b1a1", "b7a7"):
        game.make_move(move)
    model = tiny_thinknet()
    lines = play_lines(model, [game], lines=40, depth=1, repetition=2)
    slot = legal_slots(game)[game.legal_moves().index("a1b1")]
    (i,) = np.nonzero(lines.root_move[0] == slot)[0]
    assert lines.result[0, i, 0] == DRAWN  # a1b1 repeats the position after the first move


def test_reader_masks_and_ablations() -> None:
    model = tiny_thinknet()
    x, legal, games = roots(FENS)
    lines = play_lines(model, games, 3, 3).torch()
    with torch.no_grad():
        # The reader starts as the identity on the prior.
        prior, _, final, _, _ = model.read(x, legal, lines)
        torch.testing.assert_close(final, prior)
        torch.nn.init.normal_(model.reader_move[1].weight)
        _, _, normal, normal_v, _ = model.read(x, legal, lines)
        _, _, none, none_v, _ = model.read(x, legal, lines, memory="none")
        _, _, shuffled, _, _ = model.read(x, legal, lines, memory="shuffle")
        # Lines that are all invalid are the same as no memory: the padding is masked.
        empty = type(lines)(lines.planes, lines.root_move, torch.zeros_like(lines.valid), lines.result, lines.value)
        _, _, masked, masked_v, _ = model.read(x, legal, empty)
    assert not torch.allclose(normal_v, none_v) and not torch.allclose(normal, shuffled)
    torch.testing.assert_close(masked, none)
    torch.testing.assert_close(masked_v, none_v)
    assert torch.isinf(normal[~legal]).all() and torch.isfinite(normal[legal]).all()


def test_reader_input_encoder_hides_the_refined_state() -> None:
    x, legal, games = roots(FENS)
    lines = play_lines(tiny_thinknet(), games, 3, 3).torch()
    changed = {}
    for reader_input in ("refined", "encoder"):
        torch.manual_seed(0)
        model = ThinkNet(16, 2, 1, 1, loop_layers=1, prior_iterations=1, reader_input=reader_input).eval()
        torch.nn.init.normal_(model.reader_move[1].weight)
        with torch.no_grad():
            before = model.read(x, legal, lines)
            for p in model.base.loop.parameters():
                p.add_(torch.randn_like(p))
            after = model.read(x, legal, lines)
        correction = [torch.where(legal, r[2] - r[0], 0.0) for r in (before, after)]
        changed[reader_input] = not torch.allclose(*correction, atol=1e-4)
        assert not torch.allclose(before[0][legal], after[0][legal])  # the prior itself did change
    # Read from the encoder, the correction doesn't depend on what the looped block concluded.
    assert changed == {"refined": True, "encoder": False}


def test_prior_without_the_looped_block() -> None:
    torch.manual_seed(1)
    loop = LoopNet(dim=16, heads=2, enc_layers=1, loop_layers=2, iterations=1, moves_left=True).eval()
    model = ThinkNet(dim=16, heads=2, enc_layers=1, reader_layers=1, loop_layers=0, prior_iterations=0).eval()
    model.load_base(loop.state_dict())
    x, legal, _ = roots(FENS)
    with torch.no_grad():
        want_p, want_v, _ = loop(x, legal, iterations=0)
        got_p, got_v, _ = model(x, legal)
    torch.testing.assert_close(got_p, want_p)
    torch.testing.assert_close(got_v, want_v)


def test_think_and_selfplay_samples() -> None:
    model = tiny_thinknet(lines=2, depth=2)
    thought = think(model, [Game(f) for f in FENS])
    assert thought.lines.planes.shape[:3] == (3, 2, 2)
    assert np.all(np.abs(thought.final_value) <= 1)

    tb = Tablebase()
    tb.build("KQvK")
    rng = random.Random(0)
    starts = [("KQvK", f) for f, _ in random_positions(tb, "KQvK", 3, rng)] + [("KQvK", MATE_IN_ONE)]
    trajs = play_games(
        model, starts, gamma=GAMMA, act="thinker", temperature=1.0, max_plies=6, rng=rng, think=(2, 2), budget=(4, 3)
    )
    samples = make_samples(trajs, gamma=GAMMA, value_target="max")
    n = sum(len(t.positions) for t in trajs)
    assert samples.line_planes.shape == (n, 2, 2, 18, 8, 1) and samples.line_move.shape == (n, 2)
    np.testing.assert_allclose(samples.budget_policy.sum(1), 1, rtol=1e-5)

    buffer = ReplayBuffer(generations=1)
    buffer.add(0, samples)
    batch = buffer.sample(6, np.random.default_rng(0))
    assert batch["line_planes"].shape == (6, 2, 2, 18, 8, 8)
    first = trajs[0].positions[0].lines
    data = buffer.all()
    np.testing.assert_array_equal(np.unpackbits(data.line_planes[0], axis=-1), first.planes)

    model.train()
    for final_target, line_grad in (("1ply", True), ("mix", False)):
        model.zero_grad()
        parts = thinker_losses(model, batch, "cpu", final_target=final_target, line_grad=line_grad)
        sum(parts.values()).backward()
        assert all(torch.isfinite(v) for v in parts.values())
        assert model.mem_encoding.weight.grad is not None and model.base.embed.weight.grad is not None


@pytest.mark.parametrize(
    "extra",
    [
        ["targets.final_policy=mix"],
        [
            "targets.final_policy=backup",
            "targets.value=backup",
            "thinking.branch=2",
            "thinking.wide=true",
            "targets.branch_backup=mean",
        ],
    ],
)
def test_main_thinknet_generation_and_ablation(tmp_path, extra: list[str]) -> None:
    tables = Path("data/tablebases")
    if not (tables / "KQvK.dtm").exists():
        pytest.skip("no tablebases in data/tablebases (tools/dtm-build)")
    main(
        [
            "train",
            "sandbox",
            "--device",
            "cpu",
            "--out",
            str(tmp_path),
            f"data.tablebases={tables}",
            "data.endgames=[KQvK]",
            "training.generations=1",
            "selfplay.games=3",
            "selfplay.max_plies=6",
            "training.steps=2",
            "training.batch_size=4",
            "model.name=thinknet",
            "model.dim=16",
            "model.heads=2",
            "model.enc_layers=1",
            "model.reader_layers=1",
            "model.lines=2",
            "model.line_depth=2",
            "selfplay.act=thinker",
            "evaluation.value_positions=3",
            "evaluation.mate_positions=2",
            "evaluation.max_plies=4",
            *extra,
        ]
    )
    row = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert "thinker/mate_rate" in row and "thinker_nomem/mate_rate" in row and "loss_final_policy" in row
    assert isinstance(load_model(tmp_path / "gen-001.pt"), ThinkNet)

    from oxidenet.sandbox.ablation import main as ablate

    out = tmp_path / "ablation.jsonl"
    ablate(
        [
            str(tmp_path / "gen-001.pt"),
            "--tablebases",
            str(tables),
            "--depths",
            "0,2",
            "--mate-in",
            "1",
            "--positions",
            "2",
            "--mate-positions",
            "2",
            "--max-plies",
            "4",
            "--out",
            str(out),
        ]
    )
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1 + 3 * 2 and "mate_in_1" in rows[0]


def test_play_lines_branch_on_defender_replies() -> None:
    model = tiny_thinknet()
    game = Game("8/8/8/4k3/8/8/2R5/K7 w - - 0 1")
    one = play_lines(model, [game], lines=2, depth=3)
    two = play_lines(model, [game], lines=2, depth=3, branch=3)
    assert two.planes.shape[:3] == (1, 6, 3) and two.branch == 3
    for i in range(2):
        rows = slice(3 * i, 3 * i + 3)
        assert (two.root_move[0, rows] == one.root_move[0, i]).all()
        # Branch 0 is the unbranched line; the others start at ply 1 with another reply.
        np.testing.assert_array_equal(two.planes[0, 3 * i], one.planes[0, i])
        assert two.valid[0, rows, 0].tolist() == [True, False, False]
        assert two.valid[0, rows, 1:].all()
        replies = {two.planes[0, 3 * i + b, 1].tobytes() for b in range(3)}
        assert len(replies) == 3
        # The prior's probabilities of the branches' replies, in rank order, part of one distribution.
        prob = two.reply_prob[0, rows]
        assert np.all(prob > 0) and np.all(np.diff(prob) <= 0) and prob.sum() <= 1 + 1e-6
    np.testing.assert_array_equal(one.reply_prob, 1)
    assert two[0].reply_prob.shape == (6,)


def test_line_backup() -> None:
    from oxidenet.thinking.targets import line_backup

    q = np.array([0.1, 0.2, 0.3], np.float32)
    slots = np.array([10, 11, 12, -1])
    root_move = np.array([10, 10, 12, -1])
    valid = np.array([[True, True, True], [False, True, False], [True, False, False], [False] * 3])
    # Values for the side to move at each ply: the opponent at plies 0 and 2, the root side at ply 1.
    value = np.array([[0.0, 0.0, -0.5], [0.0, 0.4, 0.0], [-1.0, 0.0, 0.0], [0.0] * 3], np.float32)
    got = line_backup(q, slots, root_move, valid, value, gamma=0.9)
    # Move 10: min(0.9^3 * 0.5 at ply 2, 0.9^2 * 0.4 at ply 1); move 11 keeps q; move 12 mates at once.
    np.testing.assert_allclose(got, [min(0.9**3 * 0.5, 0.9**2 * 0.4), 0.2, 0.9], rtol=1e-6)

    # The mean weights move 10's two branches by their replies' prior probabilities; it is the min
    # with a single line (move 12), and equal weights without probabilities.
    reply_prob = np.array([0.6, 0.2, 1.0, 1.0], np.float32)
    ends = np.array([0.9**3 * 0.5, 0.9**2 * 0.4])
    mean = line_backup(q, slots, root_move, valid, value, 0.9, reply_prob, "mean")
    np.testing.assert_allclose(mean, [(0.6 * ends[0] + 0.2 * ends[1]) / 0.8, 0.2, 0.9], rtol=1e-6)
    plain = line_backup(q, slots, root_move, valid, value, 0.9, None, "mean")
    np.testing.assert_allclose(plain, [ends.mean(), 0.2, 0.9], rtol=1e-6)
    with pytest.raises(ValueError):
        line_backup(q, slots, root_move, valid, value, 0.9, reply_prob, "max")


def test_reader_children_and_old_checkpoints() -> None:
    from oxidenet.thinking.expand import expand
    from oxidenet.thinking.lines import children

    model = tiny_thinknet()
    x, legal, games = roots(FENS)
    lines = play_lines(model, games, 2, 2, branch=2)
    lines.child_slot, lines.child_value, lines.child_result = children(expand(model, games, 1.0, 2))
    mate = list(legal_slots(games[0])).index(lines.child_slot[0][games[0].legal_moves().index("h2h8")])
    assert lines.child_result[0, mate] == ROOT_WINS and lines.child_value[0, mate] == 1
    wide = lines.torch()
    state = {k: v for k, v in model.state_dict().items() if not k.startswith(("mem_branch.", "child_", "reader_q."))}
    model.load_state_dict(state)  # a checkpoint from before branches and children
    with pytest.raises(RuntimeError):
        model.load_state_dict({k: v for k, v in state.items() if not k.startswith("mem_line.")})
    with torch.no_grad():
        _, _, _, before_v, _ = model.read(x, legal, wide)
        _, _, _, narrow_v, _ = model.read(
            x, legal, type(wide)(*(getattr(wide, f) for f in ("planes", "root_move", "valid", "result", "value")), 2)
        )
        torch.testing.assert_close(before_v, narrow_v)  # zero-initialised: no effect until trained
        torch.nn.init.normal_(model.child_value.weight)
        torch.nn.init.normal_(model.mem_branch.weight)
        _, _, after, after_v, _ = model.read(x, legal, wide)
    assert not torch.allclose(before_v, after_v)
    assert torch.isinf(after[~legal]).all() and torch.isfinite(after[legal]).all()


def test_selfplay_branch_wide_backup() -> None:
    model = tiny_thinknet(lines=2, depth=3)
    tb = Tablebase()
    tb.build("KQvK")
    rng = random.Random(0)
    starts = [("KQvK", f) for f, _ in random_positions(tb, "KQvK", 3, rng)] + [("KQvK", MATE_IN_ONE)]
    trajs = play_games(
        model, starts, gamma=GAMMA, act="thinker", max_plies=5, rng=rng, think=(2, 3), branch=2, wide=True
    )
    samples = make_samples(trajs, gamma=GAMMA, value_target="backup")
    n = sum(len(t.positions) for t in trajs)
    assert samples.line_move.shape == (n, 4) and samples.child_value.shape == (n, MAX_MOVES)
    np.testing.assert_allclose(samples.backup_policy.sum(1), 1, rtol=1e-5)
    np.testing.assert_array_equal(samples.value, samples.backup_value)
    assert np.all(np.abs(samples.backup_value) <= 1)
    mated = next(t for t in trajs if t.start_fen == MATE_IN_ONE)
    assert ROOT_WINS in mated.positions[0].lines.child_result
    # The prior-weighted mean is never below the min over the same branches.
    mean = make_samples(trajs, gamma=GAMMA, value_target="backup", branch_backup="mean")
    assert np.all(mean.backup_value >= samples.backup_value - 1e-6)

    buffer = ReplayBuffer(generations=1)
    buffer.add(0, samples)
    batch = buffer.sample(5, np.random.default_rng(0))
    model.train()
    parts = thinker_losses(model, batch, "cpu", final_target="backup", branch=2)
    sum(parts.values()).backward()
    assert all(torch.isfinite(v) for v in parts.values())
    assert model.child_value.weight.grad is not None and model.mem_branch.weight.grad is not None
