"""Batched self-play: many games at once, one network call per ply for the whole batch.

Every ply, each running game is expanded: every legal move is played, the child is checked for an
exact end (mate, stalemate, insufficient material, repetition) and the non-terminal children of all
games go through the network together. That gives, for every legal move a at s,

    q(a) = -gamma * V(child)     (exact for a terminal child: gamma after a mate, 0 after a draw)

which feeds the 1-ply policy target and the `max` value target, and the network's policy and value
at the child that is played, so the next ply needs no extra call.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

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


def net_outputs(
    model: torch.nn.Module, planes: torch.Tensor, slots: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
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


@dataclass
class Position:
    """A position where a move was chosen during self-play."""

    planes: np.ndarray
    """(NUM_PLANES, 8, 8) uint8."""
    slots: np.ndarray
    """(MAX_MOVES,) int16 policy indices of the legal moves, -1 padding."""
    q: np.ndarray
    """(n_moves,) 1-ply value of each legal move, aligned with the slots."""
    value: float
    """The network's V(s) for the side to move when the move was chosen."""
    move: int
    """Index of the move played in the slots."""
    behavior_prob: float = 1.0
    """Probability the acting distribution gave the move played (1 at temperature 0)."""
    lines: object = None
    """ThinkNet: the root's lines (a `thinker.LineArrays` for this position alone), else None."""
    budget_policy: np.ndarray | None = None
    """ThinkNet: the final policy (n_moves,) of the thinker with the bigger budget, if requested."""
    prior_logits: np.ndarray | None = None
    """The prior's logits (n_moves,), if the backup's policy target keeps the prior (`targets.policy_targets`)."""


@dataclass
class Trajectory:
    """One self-play game, from the positions' point of view."""

    start_fen: str
    endgame: str
    positions: list[Position] = field(default_factory=list)
    end_value: float = 0.0
    """Value of the final position for its side to move: exact (-1 mated, 0 draw) if `terminal`, else
    the network's V (a truncated game: max plies or the 50-move rule)."""
    terminal: bool = False
    result: str = ""
    """"mate", "draw" or "truncated"."""


def _softmax(x: np.ndarray) -> np.ndarray:
    z = np.exp(x - x.max())
    return z / z.sum()


@torch.inference_mode()
def play_games(
    model: torch.nn.Module,
    starts: list[tuple[str, str]],
    *,
    gamma: float,
    temperature: float = 1.0,
    act: str = "prior",
    tau: float = 0.02,
    repetition: int = 2,
    max_plies: int = 100,
    rng: random.Random | None = None,
    device: torch.device | str = "cpu",
    think: tuple[int, int] | None = None,
    budget: tuple[int, int] | None = None,
    branch: int = 1,
    wide: bool = False,
) -> list[Trajectory]:
    """Self-play games from (endgame, FEN) start positions, all advanced together.

    Moves are sampled from the network's policy at `temperature` (`act="prior"`), from the 1-ply
    lookahead distribution softmax(q / tau) at `temperature` (`act="lookahead"`) or from a ThinkNet's
    final policy (`act="thinker"`); temperature 0 plays the most likely move. A game ends at an exact
    end (see `terminal_value`, with draws on the `repetition`-th occurrence of a position), or is
    truncated at `max_plies` or the 50-move rule.

    ThinkNet: `think` = (K, D) plays and reads K lines of depth D at every position and stores the lines
    with it (needed to train the reader); `budget` = (K', D') also stores the final policy of a thinker
    with that bigger budget (a training target). Both thinkers split their lines on `branch` defender
    replies at ply 2 and, if `wide`, see every legal move's child (the expansion's)."""
    rng = rng or random.Random()
    model.eval()
    if act == "thinker" and think is None:
        raise ValueError("act='thinker' needs think=(lines, depth)")
    if think is not None or budget is not None:
        from .thinker import think as run_thinker
    games = [Game(fen) for _, fen in starts]
    trajs = [Trajectory(start_fen=fen, endgame=eg) for eg, fen in starts]

    # The roots' own policy and value; afterwards they come from the expansion of the previous ply.
    planes = np.stack([g.encode() for g in games])
    root_logits, root_values = run_net(model, planes, np.stack([legal_slots(g) for g in games]), device)

    active = list(range(len(games)))
    while active:
        active_games = [games[i] for i in active]
        expansions = expand(model, active_games, gamma, repetition, device)
        extra = dict(branch=branch, wide=wide, expansions=expansions)
        thought = run_thinker(model, active_games, *think, repetition, device, **extra) if think else None
        big = run_thinker(model, active_games, *budget, repetition, device, **extra) if budget else None
        still = []
        for row, (i, e) in enumerate(zip(active, expansions)):
            game, traj = games[i], trajs[i]
            n = len(e.moves)
            if act == "prior":
                scores = root_logits[i][:n]
            elif act == "lookahead":
                scores = e.q / tau
            elif act == "thinker":
                scores = thought.final_logits[row][:n]
            else:
                raise ValueError(f"unknown act {act!r}")
            if temperature <= 0:
                choice, prob = int(np.argmax(scores)), 1.0
            else:
                probs = _softmax(scores.astype(np.float64) / temperature)
                choice = rng.choices(range(n), weights=probs)[0]
                prob = float(probs[choice])

            traj.positions.append(
                Position(
                    planes=game.encode(),
                    slots=e.slots.astype(np.int16),
                    q=e.q,
                    value=float(root_values[i]),
                    move=choice,
                    behavior_prob=prob,
                    lines=thought.lines[row] if thought else None,
                    budget_policy=_softmax(big.final_logits[row][:n].astype(np.float64)).astype(np.float32)
                    if big
                    else None,
                )
            )
            game.make_move(e.moves[choice])
            root_logits[i] = e.child_logits[choice]
            root_values[i] = e.child_values[choice]
            if e.terminal[choice]:
                traj.terminal = True
                traj.end_value = float(e.child_values[choice])
                traj.result = "mate" if traj.end_value < 0 else "draw"
            elif len(traj.positions) >= max_plies or game.is_fifty_move_draw():
                traj.end_value = float(e.child_values[choice])
                traj.result = "truncated"
            else:
                still.append(i)
        active = still
    return trajs

