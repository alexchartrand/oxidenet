import json
import struct
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oxidenet.checkpoint import read_checkpoint
from oxidenet.cli import main
from oxidenet.config import LoopNetConfig, ThinkNetConfig
from oxidenet.game import Game
from oxidenet.models import ThinkNet, build_model, thinknet_from_loopnet
from oxidenet.thinking.expand import dense_legal, per_slot
from oxidenet.thinking.samples import to_batch
from oxidenet.training.thinknet import (
    OTB,
    PUZZLE,
    OtbRoots,
    Root,
    anchor_losses,
    puzzle_roots,
    q_loss,
    root_samples,
    train_losses,
)


def _move(frm: int, to: int) -> int:
    return frm | to << 6  # quiet moves only (flag 0)


# 1. e3 e6 2. Nf3 Nf6 3. Nc3 Nc6 4. Bd3 Bd6 5. Rb1 Rb8 6. Ra1 Ra8: 12 quiet plies.
LINE = [(12, 20), (52, 44), (6, 21), (62, 45), (1, 18), (57, 42), (5, 19), (61, 43), (0, 1), (56, 57), (1, 0), (57, 56)]
UCI = ["e2e3", "e7e6", "g1f3", "g8f6", "b1c3", "b8c6", "f1d3", "f8d6", "a1b1", "a8b8", "b1a1", "b8a8"]
PUZZLES = """PuzzleId,Rating,FEN,Moves
p1,1000,6k1/p4ppp/8/8/8/8/8/1RR3K1 b - - 0 1,a7a6 b1b8
p2,1500,r3r1k1/1Q3ppp/8/pP6/2q5/7P/3R2P1/5R1K w - - 0 30,f1f7 c4f7 b7f7 g8f7
"""


@pytest.fixture
def oxg(tmp_path: Path) -> Path:
    """16 copies of LINE (results alternating white win / draw), so both splits have games."""
    out = bytearray(b"OXGAMES\0" + struct.pack("<HHI", 1, 0, 0))
    for i in range(16):
        out += struct.pack("<QHHHBB", i, len(LINE), 2200, 2200, 1 if i % 2 else 3, 0)
        out += struct.pack(f"<{len(LINE)}H", *(_move(f, t) for f, t in LINE))
    path = tmp_path / "games.oxg"
    path.write_bytes(bytes(out))
    return path


@pytest.fixture
def loopnet(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    config = LoopNetConfig(dim=32, heads=4, enc_layers=1, loop_layers=1, iterations=2, moves_left=False)
    path = tmp_path / "loopnet.pt"
    torch.save({"model": build_model(config).state_dict(), "config": {"model": config.model_dump()}}, path)
    return path


def train(init_from: Path, out: Path, *overrides: str) -> None:
    assert (
        main(["train", "thinknet", "--init-from", str(init_from), "--out", str(out), "--device", "cpu", *overrides])
        == 0
    )


def small(oxg: Path) -> list[str]:
    return [
        f"data.path={oxg}",
        "data.min_elo=0",
        "data.val_fraction=0.5",
        "data.min_ply=2",
        "model.lines=2",
        "model.line_depth=2",
        "training.roots=8",
        "training.steps=2",
        "training.batch_size=4",
        "evaluation.roots=4",
    ]


def tiny_thinknet(loopnet: Path) -> ThinkNet:
    config = ThinkNetConfig(
        dim=32, heads=4, enc_layers=1, loop_layers=1, prior_iterations=1, reader_layers=1, lines=2, line_depth=2
    )
    return thinknet_from_loopnet(config, read_checkpoint(loopnet)[0]["model"]).eval()


def test_otb_roots_keep_the_history(oxg: Path) -> None:
    roots = OtbRoots(oxg, min_elo=0, split="train", val_fraction=0.5, min_ply=4).sample(20, np.random.default_rng(0))
    assert len(roots) == 20
    for root in roots:
        assert root.game.ply >= 4 and root.move == UCI[root.game.ply] and root.source == OTB
        assert root.result in (1.0, -1.0, 0.0)
        # The game's moves so far are kept (repetitions in the lines count the game's history).
        assert root.game.moves() == UCI[: root.game.ply]
    with pytest.raises(ValueError):
        OtbRoots(oxg, min_elo=0, split="train", val_fraction=0.5, min_ply=40).sample(1, np.random.default_rng(0))


def test_puzzle_roots(tmp_path: Path) -> None:
    path = tmp_path / "puzzles.csv"
    path.write_text(PUZZLES)
    roots = puzzle_roots(path)
    assert [r.move for r in roots] == ["b1b8", "c4f7", "g8f7"]
    assert all(r.source == PUZZLE and r.move in r.game.legal_moves() for r in roots)


@pytest.mark.parametrize("branch_backup", ["min", "mean"])
def test_root_samples_and_losses(oxg: Path, loopnet: Path, branch_backup: str) -> None:
    model = tiny_thinknet(loopnet)
    roots = OtbRoots(oxg, min_elo=0, split="train", val_fraction=0.5, min_ply=2).sample(6, np.random.default_rng(1))
    roots.append(Root(Game("6k1/p4ppp/8/8/8/8/p7/1RR3K1 w - - 0 1"), "b1b8", 0.0, PUZZLE))
    samples = root_samples(
        model,
        roots,
        lines=2,
        depth=2,
        branch=2,
        wide=True,
        gamma=1.0,
        tau=0.05,
        branch_backup=branch_backup,
        repetition=2,
        device="cpu",
        chunk=4,
    )
    assert len(samples) == 7 and samples.line_move.shape == (7, 4)
    np.testing.assert_allclose(samples.backup_policy.sum(1), 1, rtol=1e-5)
    np.testing.assert_array_equal(samples.value, samples.backup_value)
    assert samples.backup_value[-1] == 1.0  # b1b8 mates: an exact 1-ply end
    assert samples.source.tolist() == [OTB] * 6 + [PUZZLE]
    moves = [r.game.legal_moves().index(r.move) for r in roots]
    assert samples.move.tolist() == moves

    # q_backup is the target's own: its softmax is the policy target, its max the value.
    q = np.where(samples.slots >= 0, samples.backup_q, -np.inf)
    np.testing.assert_allclose(q.max(1), samples.backup_value)
    expected = np.exp((q - q.max(1, keepdims=True)) / 0.05)
    np.testing.assert_allclose(samples.backup_policy, expected / expected.sum(1, keepdims=True), atol=1e-5)

    batch = to_batch(samples, np.arange(len(samples)))
    model.train()
    losses, stats = train_losses(model, batch, "cpu", branch=2)
    sum(losses.values()).backward()
    assert all(torch.isfinite(v) for v in losses.values())
    assert model.reader_move[1].weight.grad is not None and model.reader_q[1].weight.grad.abs().sum() > 0
    assert stats["changed"].sum() == 0  # a new reader plays the prior's move
    # Without the puzzles' values, the value losses are those of the OTB roots alone.
    with torch.no_grad():
        no_puzzle, _ = train_losses(model, batch, "cpu", branch=2, puzzle_value=False)
        otb_only, _ = train_losses(model, to_batch(samples, np.arange(6)), "cpu", branch=2)
    for k in ("prior_value", "final_value"):
        torch.testing.assert_close(no_puzzle[k], otb_only[k], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(no_puzzle["final_policy"], losses["final_policy"].detach(), rtol=1e-4, atol=1e-5)
    # A new reader is the identity on the prior: same top move, and the prior distills itself.
    torch.testing.assert_close(stats["prior_top1"], stats["final_top1"])
    # With the prior's own top moves as labels, top-1 is 1 everywhere.
    with torch.no_grad():
        prior = model(batch["planes"].float(), dense_legal(batch["slots"]))[0]
        batch["move"] = per_slot(prior, batch["slots"]).argmax(-1)
        _, stats = train_losses(model, batch, "cpu", branch=2)
    assert stats["prior_top1"].tolist() == [1.0] * len(samples)


def test_prior_target_and_mean_value(oxg: Path, loopnet: Path) -> None:
    model = tiny_thinknet(loopnet)
    roots = OtbRoots(oxg, min_elo=0, split="train", val_fraction=0.5, min_ply=2).sample(6, np.random.default_rng(1))
    roots.append(Root(Game("6k1/p4ppp/8/8/8/8/p7/1RR3K1 w - - 0 1"), "b1b8", 0.0, PUZZLE))
    think = dict(lines=2, depth=2, branch=2, wide=True, gamma=1.0, branch_backup="mean", repetition=2, device="cpu")
    new = root_samples(model, roots, tau=0.05, target_prior=True, value_target="mean", **think)
    old = root_samples(model, roots, tau=0.05, **think)
    with torch.no_grad():
        planes, slots = torch.from_numpy(new.planes).float(), torch.from_numpy(new.slots.astype(np.int64))
        prior = torch.softmax(per_slot(model(planes, dense_legal(slots))[0], slots), -1).numpy()
    # The old target times the prior, renormalised.
    expected = old.backup_policy * prior
    np.testing.assert_allclose(new.backup_policy, expected / expected.sum(1, keepdims=True), atol=1e-4)
    # z is a mean of q: at most the max, which the old target keeps.
    np.testing.assert_allclose(new.backup_value, old.backup_value, atol=1e-6)
    assert (new.value <= new.backup_value + 1e-6).all() and (new.value < new.backup_value - 1e-6).any()
    # A huge tau says nothing about the moves: the target is the prior.
    flat = root_samples(model, roots, tau=1e6, target_prior=True, **think)
    np.testing.assert_allclose(flat.backup_policy, prior, atol=1e-4)


def test_anchor_losses_match_the_roots_anchors(oxg: Path, loopnet: Path) -> None:
    model = tiny_thinknet(loopnet)
    otb = OtbRoots(oxg, min_elo=0, split="train", val_fraction=0.5, min_ply=0)
    n = 5
    # The same positions as roots: the rng draws the anchor's indices.
    idx = np.sort(np.random.default_rng(3).integers(0, len(otb.positions), n)).astype(np.uint64)
    results = otb.positions.get_batch(idx)[4]
    roots = [Root(g, m, float(r), OTB) for (g, m), r in zip(otb.positions.games(idx.tolist()), results)]
    samples = root_samples(model, roots, lines=2, depth=2, branch=1, wide=True, gamma=1.0, tau=0.05,
                           branch_backup="min", repetition=2, device="cpu")  # fmt: skip
    with torch.no_grad():
        losses, _ = train_losses(model, to_batch(samples, np.arange(n)), "cpu", branch=1)
        anchors = anchor_losses(model, otb.positions, n, np.random.default_rng(3), "cpu")
    for k in ("human", "result"):
        torch.testing.assert_close(anchors[k], losses[k], rtol=1e-4, atol=1e-5)


def test_q_loss_weighs_the_lined_moves_as_the_others() -> None:
    q = torch.tensor([[1.0, 0.0, 0.0, 9.0], [0.0, 2.0, 9.0, 9.0]])
    legal = torch.tensor([[True, True, True, False], [True, True, False, False]])
    lined = torch.tensor([[True, False, False, True], [False, False, True, True]])
    # Root 1: half the lined move's error (1), half the two others' (0). Root 2 has no lined move: the mean of 0, 4.
    torch.testing.assert_close(q_loss(q, torch.zeros_like(q), legal, lined), torch.tensor((0.5 + 2.0) / 2))


def test_drop_the_loop_for_a_deeper_reader(tmp_path: Path, oxg: Path, loopnet: Path) -> None:
    out = tmp_path / "run"
    train(loopnet, out, *small(oxg), "training.generations=1", "model.loop_layers=0", "model.prior_iterations=0",
          "model.reader_layers=2", "model.reader_input=encoder", "training.q_weight=1")  # fmt: skip
    state = torch.load(out / "gen-001.pt", weights_only=False)["model"]
    assert not any(k.startswith("base.loop.") for k in state) and any(k.startswith("reader.1.") for k in state)
    assert state["reader_q.1.weight"].abs().sum() > 0
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert {"train/q", "val/q", "val/changed"} <= rows[1].keys() and rows[0]["val/changed"] == 0


def test_freeze_prior_trains_the_reader_only(tmp_path: Path, oxg: Path, loopnet: Path) -> None:
    out = tmp_path / "run"
    train(loopnet, out, *small(oxg), "training.generations=2", "training.save_every=1", "training.freeze_prior=1", "model.reader_layers=1",
          "thinking.wide=true", "targets.keep_prior=true", "targets.value=mean", "training.anchor_batch=4")  # fmt: skip
    start = torch.load(loopnet, weights_only=False)["model"]
    gens = [torch.load(out / f"gen-00{g}.pt", weights_only=False)["model"] for g in (1, 2)]
    base = [k for k in gens[0] if k.startswith("base.")]
    assert base and all(torch.equal(gens[0][k], start[k.removeprefix("base.")]) for k in base)
    assert any(not torch.equal(gens[0][k], gens[1][k]) for k in base)  # trains again in generation 2
    assert gens[0]["reader_move.1.weight"].abs().sum() > 0


def test_main_runs_and_continues(tmp_path: Path, oxg: Path, loopnet: Path) -> None:
    from oxidenet.checkpoint import load_model

    puzzles = tmp_path / "puzzles.csv"
    puzzles.write_text(PUZZLES)
    out = tmp_path / "run"
    common = [
        *small(oxg),
        "thinking.branch=2",
        "targets.branch_backup=mean",
        "thinking.wide=true",
        f"data.puzzles={puzzles}",
        "data.puzzle_fraction=0.25",
        f"evaluation.puzzles={puzzles}",
        "training.puzzle_weight=0.5",
    ]
    train(loopnet, out, *common, "training.generations=2", "model.reader_layers=1")
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["generation"] for r in rows] == [0, 1, 2]  # generation 0: before training
    assert all({"val/drift", "val/v_prior", "puzzles/thinker_nomem"} <= r.keys() for r in rows)
    assert "train/loss" not in rows[0] and "train/loss" in rows[1]
    model = load_model(out / "gen-002.pt")
    assert isinstance(model, ThinkNet) and len(model.reader) == 1

    again = tmp_path / "again"
    train(out / "gen-002.pt", again, *common, "training.generations=1")
    assert (again / "gen-001.pt").exists()


def test_build_puzzle_set(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_puzzle_set", Path(__file__).parents[1] / "scripts/build_puzzle_set.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    header = "PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags\n"
    rows = [
        "a1,6k1/p4ppp/8/8/8/8/8/1RR3K1 b - - 0 1,a7a6 b1b8,1000,80,90,500,mateIn1,u,",  # same id as evaluation
        "a2,FEN-EVAL,a7a6 b1b8,1000,80,90,500,mateIn1,u,",  # same FEN as evaluation
        "a3,FEN3,a7a6 b1b8,1000,150,90,500,mateIn1,u,",  # rating deviation too high
        "a4,FEN4,a7a6 b1b8,1000,80,90,10,mateIn1,u,",  # too few plays
    ] + [f"k{i},FEN-K{i},a7a6 b1b8,{1000 + i},80,90,500,mateIn1,u," for i in range(5)]
    source = tmp_path / "lichess.csv"
    source.write_text(header + "\n".join(rows) + "\n")
    exclude = tmp_path / "eval.csv"
    exclude.write_text("PuzzleId,Rating,PGN,Solution,FEN,Moves\na1,1000,,,X,a b\nzz,1000,,,FEN-EVAL,a b\n")
    counts = module.build(source, exclude, tmp_path / "out", heldout=2, max_rating_deviation=100, min_plays=100, seed=0)
    assert counts == {"read": 9, "excluded": 2, "filtered": 2, "heldout": 2, "train": 3}

    from oxidenet.evaluation.puzzles import read_puzzles

    held = read_puzzles(tmp_path / "out/puzzles-heldout.csv")
    train = read_puzzles(tmp_path / "out/puzzles-train.csv")
    assert {p.id for p in held} | {p.id for p in train} == {f"k{i}" for i in range(5)}
    assert train[0].moves == ["a7a6", "b1b8"]
