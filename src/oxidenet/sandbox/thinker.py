"""ThinkNet's lines, played on the real board, and the thinker's decision (brain.md, "ThinkNet: thinking
on the board").

From each root, the K moves with the highest prior are played, then every line follows the prior's
top move for D - 1 more plies; all lines of all roots advance together, one batched network call per
ply (which also gives each line position's value, stored with the lines). A line stops early when the rules end it (mate, stalemate, insufficient material, repetition):
its last position then carries the exact result. The reader (`ThinkNet.read`) turns the root and the
lines into the final policy and value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from oxidenet.game import NUM_PLANES, Game
from oxidenet.models import Lines, ThinkNet, expected_score
from oxidenet.models.thinknet import DRAWN, ROOT_LOSES, ROOT_WINS

from .actor import EVAL_CHUNK, MAX_MOVES, dense_legal, legal_slots, run_net, terminal_value


@dataclass
class LineArrays:
    """`Lines` as numpy arrays, planes uint8 (N, K, D, NUM_PLANES, 8, 8), root_move int64 (N, K) policy
    indices (-1: no line), valid bool (N, K, D), result int8 (N, K, D), value float32 (N, K, D)."""

    planes: np.ndarray
    root_move: np.ndarray
    valid: np.ndarray
    result: np.ndarray
    value: np.ndarray

    @staticmethod
    def empty(n: int, lines: int, depth: int) -> LineArrays:
        return LineArrays(
            np.zeros((n, lines, depth, NUM_PLANES, 8, 8), np.uint8),
            np.full((n, lines), -1, np.int64),
            np.zeros((n, lines, depth), bool),
            np.zeros((n, lines, depth), np.int8),
            np.zeros((n, lines, depth), np.float32),
        )

    def __getitem__(self, i) -> LineArrays:
        return LineArrays(self.planes[i], self.root_move[i], self.valid[i], self.result[i], self.value[i])

    def torch(self, device: torch.device | str = "cpu") -> Lines:
        return Lines(
            torch.from_numpy(self.planes).to(device),
            torch.from_numpy(self.root_move.astype(np.int64)).to(device),
            torch.from_numpy(self.valid).to(device),
            torch.from_numpy(self.result.astype(np.int64)).to(device),
            torch.from_numpy(self.value.astype(np.float32)).to(device),
        )


def play_lines(
    model: torch.nn.Module,
    games: list[Game],
    lines: int,
    depth: int,
    repetition: int = 2,
    device: torch.device | str = "cpu",
    root_logits: np.ndarray | None = None,
) -> LineArrays:
    """The K = `lines` lines of D = `depth` plies from each game (left unchanged). `root_logits` (N,
    MAX_MOVES), the prior at the roots, saves a network call if the caller has it."""
    out = LineArrays.empty(len(games), lines, depth)
    if lines == 0 or depth == 0 or not games:
        return out
    if root_logits is None:
        root_logits, _ = run_net(
            model, np.stack([g.encode() for g in games]), np.stack([legal_slots(g) for g in games]), device
        )

    walkers: list[tuple[int, int, Game]] = []
    for g, game in enumerate(games):
        moves, slots = game.legal_moves(), legal_slots(game)
        order = np.argsort(-root_logits[g][: len(moves)], kind="stable")[:lines]
        for i, m in enumerate(order):
            line = game.copy()
            line.make_move(moves[m])
            out.root_move[g, i] = slots[m]
            walkers.append((g, i, line))

    for j in range(depth):
        going = []
        for g, i, line in walkers:
            out.planes[g, i, j] = line.encode()
            out.valid[g, i, j] = True
            value = terminal_value(line, repetition)
            if value is None:
                going.append((g, i, line))
                continue
            out.value[g, i, j] = value
            # The side to move at ply j (after j + 1 moves) is the opponent when j is even.
            root_value = -value if j % 2 == 0 else value
            out.result[g, i, j] = ROOT_WINS if root_value > 0 else ROOT_LOSES if root_value < 0 else DRAWN
        if not going:
            break
        logits, values = run_net(
            model,
            np.stack([out.planes[g, i, j] for g, i, _ in going]),
            np.stack([legal_slots(line) for *_, line in going]),
            device,
        )
        for row, (g, i, line) in enumerate(going):
            out.value[g, i, j] = values[row]
            if j < depth - 1:
                line.make_move(line.legal_moves()[int(np.argmax(logits[row]))])
        walkers = going
    return out


def per_slot(logits: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """(N, MAX_MOVES) logits of the padded legal moves from (N, POLICY_SIZE) logits, -inf padding."""
    return logits.gather(1, slots.clamp(min=0)).masked_fill(slots < 0, float("-inf"))


@dataclass
class Thought:
    """The thinker's view of N roots: the lines, the prior and the final policy and value. Logits are per
    legal move (N, MAX_MOVES) with -inf padding, values (N,) expected scores for the side to move."""

    lines: LineArrays
    prior_logits: np.ndarray
    prior_value: np.ndarray
    final_logits: np.ndarray
    final_value: np.ndarray


@torch.inference_mode()
def think(
    model: ThinkNet,
    games: list[Game],
    lines: int | None = None,
    depth: int | None = None,
    repetition: int = 2,
    device: torch.device | str = "cpu",
    memory: str = "normal",
) -> Thought:
    """Plays the lines from every game (K = `lines`, D = `depth`, default the model's) and reads them."""
    model.eval()
    k = model.lines if lines is None else lines
    d = model.depth if depth is None else depth
    planes = np.stack([g.encode() for g in games])
    slots = np.stack([legal_slots(g) for g in games])
    prior_logits, prior_value = run_net(model, planes, slots, device)
    line_arrays = play_lines(model, games, k, d, repetition, device, root_logits=prior_logits)

    final_logits = np.empty_like(prior_logits)
    final_value = np.empty_like(prior_value)
    chunk = max(1, EVAL_CHUNK // max(1, k * d))
    for start in range(0, len(games), chunk):
        sl = slice(start, start + chunk)
        s = torch.from_numpy(slots[sl]).to(device)
        _, _, logits, value = model.read(
            torch.from_numpy(planes[sl]).to(device).float(), dense_legal(s), line_arrays[sl].torch(device), memory
        )
        final_logits[sl] = per_slot(logits, s).float().cpu().numpy()
        final_value[sl] = expected_score(value.float()).cpu().numpy()
    return Thought(line_arrays, prior_logits, prior_value, final_logits, final_value)


__all__ = ["LineArrays", "MAX_MOVES", "Thought", "per_slot", "play_lines", "think"]
