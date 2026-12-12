"""Expanding positions: every legal move of many games is played, the child is checked for an exact end
(mate, stalemate, insufficient material, repetition) and all the non-terminal children go through the
network together. That gives, for every legal move a at s,

    q(a) = -gamma * V(child)     (exact for a terminal child: gamma after a mate, 0 after a draw)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from oxidenet.game import POLICY_SIZE, Game
from oxidenet.models import expected_score

MAX_MOVES = 218
"""Legal-move slots per position: the most any legal chess position has."""

EVAL_CHUNK = 2048
"""Positions per network call: bounds memory when a ply has many children."""


def terminal_value(game: Game, repetition: int) -> float | None:
    """The exact value for the side to move if the game is over by the rules: -1 if checkmated, 0 for
    a stalemate, insufficient material or a position seen `repetition` times. None otherwise.
    The 50-move rule is not an end here: the input planes have no move counter, so a 50-move draw
    is treated as a truncation (bootstrapped from V) by the actor."""
    if game.is_checkmate():
        return -1.0
    if game.is_stalemate() or game.is_insufficient_material() or game.repetition_count() >= repetition - 1:
        return 0.0
    return None


def legal_slots(game: Game) -> np.ndarray:
    """(MAX_MOVES,) int64 policy indices of the legal moves, aligned with game.legal_moves(), -1 padding."""
    idx = game.legal_move_indices()
    out = np.full(MAX_MOVES, -1, dtype=np.int64)
    out[: len(idx)] = idx
    return out


def dense_legal(slots: torch.Tensor) -> torch.Tensor:
    """(N, POLICY_SIZE) bool mask from (N, MAX_MOVES) padded indices. Padding writes False at index 0
    (a1a1), which is never a legal move."""
    legal = torch.zeros(slots.shape[0], POLICY_SIZE, dtype=torch.bool, device=slots.device)
    return legal.scatter_(1, slots.clamp(min=0), slots >= 0)


def net_outputs(model: torch.nn.Module, planes: torch.Tensor, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(per-move logits (..., N, MAX_MOVES) with -inf padding, value logits (..., N, 3)) for float planes
    and padded legal indices. A LoopNet in training mode returns every iteration on a leading axis."""
    logits, value, _ = model(planes, dense_legal(slots))
    index = slots.clamp(min=0)
    move_logits = logits.gather(-1, index.expand(*logits.shape[:-1], -1) if logits.dim() == 3 else index)
    return move_logits.masked_fill(slots < 0, float("-inf")), value


@torch.inference_mode()
def run_net(
    model: torch.nn.Module, planes: np.ndarray, slots: np.ndarray, device: torch.device | str = "cpu"
) -> tuple[np.ndarray, np.ndarray]:
    """(per-move logits (N, MAX_MOVES), -inf padding; values (N,) as expected scores) for uint8 planes
    (N, NUM_PLANES, 8, 8) and padded legal indices (N, MAX_MOVES), in chunks of EVAL_CHUNK."""
    logits_out = np.empty(slots.shape, dtype=np.float32)
    values_out = np.empty(len(slots), dtype=np.float32)
    for start in range(0, len(slots), EVAL_CHUNK):
        end = start + EVAL_CHUNK
        x = torch.from_numpy(planes[start:end]).to(device).float()
        s = torch.from_numpy(slots[start:end]).to(device)
        logits, value = net_outputs(model, x, s)
        logits_out[start:end] = logits.float().cpu().numpy()
        values_out[start:end] = expected_score(value.float()).cpu().numpy()
    return logits_out, values_out


@dataclass
class Expansion:
    """One position's legal moves and what the network and the rules say about each child."""

    moves: list[str]
    slots: np.ndarray
    """(MAX_MOVES,) policy indices of the moves, -1 padding."""
    q: np.ndarray
    """(n_moves,) value of each move for the side to move: -gamma * V(child), exact if the child is terminal."""
    terminal: np.ndarray
    """(n_moves,) bool: the child is over by the rules."""
    child_logits: np.ndarray
    """(n_moves, MAX_MOVES) the network's per-move logits at each child (-inf if terminal)."""
    child_values: np.ndarray
    """(n_moves,) the child's value for its side to move: exact if terminal, else the network's."""


def expand(
    model: torch.nn.Module,
    games: list[Game],
    gamma: float,
    repetition: int,
    device: torch.device | str = "cpu",
) -> list[Expansion]:
    """Plays every legal move of every game, with one batched network call for all the non-terminal
    children. The games are left unchanged."""
    planes, slots, owners = [], [], []
    per_game = []
    for g, game in enumerate(games):
        moves = game.legal_moves()
        exact = np.full(len(moves), np.nan, dtype=np.float32)
        for i, move in enumerate(moves):
            game.make_move(move)
            value = terminal_value(game, repetition)
            if value is None:
                planes.append(game.encode())
                slots.append(legal_slots(game))
                owners.append((g, i))
            else:
                exact[i] = value
            game.unmake_move()
        per_game.append((moves, exact))

    if planes:
        logits, values = run_net(model, np.stack(planes), np.stack(slots), device)
    else:
        logits, values = np.empty((0, MAX_MOVES), np.float32), np.empty(0, np.float32)

    out = []
    for g, (moves, exact) in enumerate(per_game):
        n = len(moves)
        out.append(
            Expansion(
                moves=moves,
                slots=legal_slots(games[g]),
                q=np.zeros(n, np.float32),
                terminal=~np.isnan(exact),
                child_logits=np.full((n, MAX_MOVES), -np.inf, np.float32),
                child_values=np.nan_to_num(exact),
            )
        )
    for row, (g, i) in enumerate(owners):
        out[g].child_logits[i] = logits[row]
        out[g].child_values[i] = values[row]
    for e in out:
        e.q = (-gamma * e.child_values).astype(np.float32)
    return out


def per_slot(logits: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """(N, MAX_MOVES) logits of the padded legal moves from (N, POLICY_SIZE) logits, -inf padding."""
    return logits.gather(1, slots.clamp(min=0)).masked_fill(slots < 0, float("-inf"))
