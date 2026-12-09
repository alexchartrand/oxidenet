import pytest

torch = pytest.importorskip("torch")

from oxidenet.game import POLICY_SIZE, Game  # noqa: E402
from oxidenet.legality import Legality, report, score, unmasked_policy  # noqa: E402
from oxidenet.models import MLP, LoopNet  # noqa: E402


def test_score_counts_legal_top_moves() -> None:
    legal = torch.zeros(3, 8, dtype=torch.bool)
    legal[0, :6] = True  # 6 legal moves, logits favour them
    legal[1, :6] = True  # 6 legal moves, 2nd and 4th best are illegal
    legal[2, :2] = True  # 2 legal moves: not counted for top-5
    logits = torch.tensor(
        [
            [9, 8, 7, 6, 5, 4, 0, 0],
            [9, 0, 7, 0, 5, 4, 8, 6],
            [0, 9, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.float,
    )
    r = score(logits, legal)
    assert r == Legality(positions=3, top1=3, topk_positions=2, topk_all=1, topk_legal=8)


def test_report_and_sum() -> None:
    r = Legality(4, 3, 2, 1, 7) + Legality(0, 0, 0, 0, 0)
    text = report({"OTB": r})
    assert "| OTB | 4 | 75.0% | 2 | 50.0% | 70.0% |" in text


@pytest.mark.parametrize(
    "model",
    [MLP(hidden=32, depth=1), LoopNet(dim=32, heads=2, enc_layers=1, loop_layers=1, iterations=1)],
)
def test_unmasked_policy_covers_every_slot(model: torch.nn.Module) -> None:
    planes = torch.from_numpy(Game().encode()).float().unsqueeze(0)
    logits = unmasked_policy(model.eval(), planes)
    assert logits.shape == (1, POLICY_SIZE) and torch.isfinite(logits).all()
