"""ThinkNet's lines, played on the real board, and the thinker's decision (docs/brain.md, "ThinkNet: thinking
on the board").

From each root, the K moves with the highest prior are played, then every line follows the prior's
top move for D - 1 more plies (with `branch` B > 1, each root move's line splits on the defender's
top-B replies at ply 2: K x B lines); all lines of all roots advance together, one batched network call per
ply (which also gives each line position's value, stored with the lines). A line stops early when the rules end it (mate, stalemate, insufficient material, repetition):
its last position then carries the exact result. With `wide`, the children of every legal root move
(full width at ply 1) are given too. The reader (`ThinkNet.read`) turns the root, the children and the
lines into the final policy and value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from oxidenet.game import NUM_PLANES, Game
from oxidenet.models import Lines, ThinkNet, expected_score
from oxidenet.models.thinknet import DRAWN, NONE, ROOT_LOSES, ROOT_WINS

from .actor import (
    EVAL_CHUNK,
    MAX_MOVES,
    Expansion,
    dense_legal,
    expand,
    legal_slots,
    run_net,
    terminal_value,
)


@dataclass
class LineArrays:
    """`Lines` as numpy arrays, planes uint8 (N, L, D, NUM_PLANES, 8, 8), root_move int64 (N, L) policy
    indices (-1: no line), valid bool (N, L, D), result int8 (N, L, D), value float32 (N, L, D), with
    L = K x `branch` lines. reply_prob float32 (N, L): the prior's probability of the reply that starts
    the line's branch at ply 1 (1 without branching; `targets.line_backup`'s mean weights). Full width at ply 1 (or None): child_slot int64 (N, MAX_MOVES) the root's
    legal moves (-1 padding), child_value float32 and child_result int8 (N, MAX_MOVES) from the root
    side's point of view."""

    planes: np.ndarray
    root_move: np.ndarray
    valid: np.ndarray
    result: np.ndarray
    value: np.ndarray
    branch: int = 1
    reply_prob: np.ndarray | None = None
    child_slot: np.ndarray | None = None
    child_value: np.ndarray | None = None
    child_result: np.ndarray | None = None

    @staticmethod
    def empty(n: int, lines: int, depth: int, branch: int = 1) -> LineArrays:
        k = lines * branch
        return LineArrays(
            np.zeros((n, k, depth, NUM_PLANES, 8, 8), np.uint8),
            np.full((n, k), -1, np.int64),
            np.zeros((n, k, depth), bool),
            np.zeros((n, k, depth), np.int8),
            np.zeros((n, k, depth), np.float32),
            branch,
            np.ones((n, k), np.float32),
        )

    def __getitem__(self, i) -> LineArrays:
        child = (
            (None,) * 3 if self.child_slot is None else (self.child_slot[i], self.child_value[i], self.child_result[i])
        )
        reply = None if self.reply_prob is None else self.reply_prob[i]
        return LineArrays(
            self.planes[i], self.root_move[i], self.valid[i], self.result[i], self.value[i], self.branch, reply, *child
        )

    def torch(self, device: torch.device | str = "cpu") -> Lines:
        t = lambda a, dtype: None if a is None else torch.from_numpy(a.astype(dtype)).to(device)
        return Lines(
            torch.from_numpy(self.planes).to(device),
            t(self.root_move, np.int64),
            torch.from_numpy(self.valid).to(device),
            t(self.result, np.int64),
            t(self.value, np.float32),
            self.branch,
            t(self.child_slot, np.int64),
            t(self.child_value, np.float32),
            t(self.child_result, np.int64),
        )


def root_result(value: float) -> int:
    """The line result for an end whose exact value is `value` for the root side."""
    return ROOT_WINS if value > 0 else ROOT_LOSES if value < 0 else DRAWN


def children(expansions: list[Expansion]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(child_slot, child_value, child_result) arrays (N, MAX_MOVES) from the roots' expansions."""
    n = len(expansions)
    slot = np.full((n, MAX_MOVES), -1, np.int64)
    value = np.zeros((n, MAX_MOVES), np.float32)
    result = np.zeros((n, MAX_MOVES), np.int8)
    for g, e in enumerate(expansions):
        m = len(e.moves)
        slot[g, :m] = e.slots[:m]
        value[g, :m] = -e.child_values
        result[g, :m] = [root_result(-v) if t else NONE for v, t in zip(e.child_values, e.terminal)]
    return slot, value, result


def play_lines(
    model: torch.nn.Module,
    games: list[Game],
    lines: int,
    depth: int,
    repetition: int = 2,
    device: torch.device | str = "cpu",
    root_logits: np.ndarray | None = None,
    branch: int = 1,
) -> LineArrays:
    """The K = `lines` lines of D = `depth` plies from each game (left unchanged), each split into
    `branch` lines on the defender's top replies at ply 2 (line i * branch + b follows the reply of rank
    b; the ply-0 position is only valid in b = 0, a reply rank the defender doesn't have leaves its
    line empty, and `reply_prob` keeps the prior's probability of each branch's reply). `root_logits` (N, MAX_MOVES), the prior at the roots, saves a network call if the
    caller has it."""
    out = LineArrays.empty(len(games), lines, depth, branch)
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
            out.root_move[g, i * branch : (i + 1) * branch] = slots[m]
            walkers.append((g, i * branch, line))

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
            out.result[g, i, j] = root_result(-value if j % 2 == 0 else value)
        if not going:
            break
        logits, values = run_net(
            model,
            np.stack([out.planes[g, i, j] for g, i, _ in going]),
            np.stack([legal_slots(line) for *_, line in going]),
            device,
        )
        walkers = []
        for row, (g, i, line) in enumerate(going):
            out.value[g, i, j] = values[row]
            if j == depth - 1:
                continue
            moves = line.legal_moves()
            if j == 0 and branch > 1:
                reply_logits = logits[row][: len(moves)]
                probs = np.exp(reply_logits - reply_logits.max())
                probs /= probs.sum()
                for b, m in enumerate(np.argsort(-reply_logits, kind="stable")[:branch]):
                    out.reply_prob[g, i + b] = probs[m]
                    reply = line.copy()
                    reply.make_move(moves[m])
                    walkers.append((g, i + b, reply))
            else:
                line.make_move(moves[int(np.argmax(logits[row]))])
                walkers.append((g, i, line))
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
    branch: int = 1,
    wide: bool = False,
    expansions: list[Expansion] | None = None,
) -> Thought:
    """Plays the lines from every game (K = `lines`, D = `depth`, default the model's; `branch` replies
    at ply 2) and reads them, with every legal move's child if `wide` (from `expansions` if the caller
    has them; a child's value doesn't depend on the gamma `expand` applies to q)."""
    model.eval()
    k = model.lines if lines is None else lines
    d = model.depth if depth is None else depth
    planes = np.stack([g.encode() for g in games])
    slots = np.stack([legal_slots(g) for g in games])
    prior_logits, prior_value = run_net(model, planes, slots, device)
    line_arrays = play_lines(model, games, k, d, repetition, device, root_logits=prior_logits, branch=branch)
    if wide:
        if expansions is None:
            expansions = expand(model, games, 1.0, repetition, device)
        line_arrays.child_slot, line_arrays.child_value, line_arrays.child_result = children(expansions)

    final_logits = np.empty_like(prior_logits)
    final_value = np.empty_like(prior_value)
    chunk = max(1, EVAL_CHUNK // max(1, k * branch * d))
    for start in range(0, len(games), chunk):
        sl = slice(start, start + chunk)
        s = torch.from_numpy(slots[sl]).to(device)
        _, _, logits, value = model.read(
            torch.from_numpy(planes[sl]).to(device).float(), dense_legal(s), line_arrays[sl].torch(device), memory
        )
        final_logits[sl] = per_slot(logits, s).float().cpu().numpy()
        final_value[sl] = expected_score(value.float()).cpu().numpy()
    return Thought(line_arrays, prior_logits, prior_value, final_logits, final_value)


__all__ = ["MAX_MOVES", "LineArrays", "Thought", "children", "per_slot", "play_lines", "root_result", "think"]
