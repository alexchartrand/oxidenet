"""Checking a network against the DTM tablebases: its values against the exact ones, and the mate test
(mate rate and excess length when playing the attacker against a perfect defender)."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable

import numpy as np
import torch

from oxidenet._core import Tablebase
from oxidenet.game import Game
from oxidenet.thinking.expand import expand, legal_slots, run_net
from oxidenet.thinking.lines import think

from .positions import exact_value

Chooser = Callable[[list[Game]], list[str]]
"""Picks a move (UCI) for each game, the side to move being the attacker."""


def value_metrics(
    model: torch.nn.Module,
    positions: list[tuple[str, str, int]],
    gamma: float,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """The network's values on (endgame, FEN, DTM) positions against `exact_value`: sign accuracy
    (winning vs losing side to move), Pearson correlation within the winning and within the losing
    positions, and mean absolute error, overall and per endgame (keys "<endgame>/value_sign_acc")."""
    games = [Game(fen) for _, fen, _ in positions]
    planes = np.stack([g.encode() for g in games])
    _, values = run_net(model, planes, np.stack([legal_slots(g) for g in games]), device)
    exact = np.array([exact_value(dtm, gamma) for *_, dtm in positions], dtype=np.float32)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, (eg, _, _) in enumerate(positions):
        groups[eg].append(i)

    def corr(v: np.ndarray, e: np.ndarray) -> float:
        return float(np.corrcoef(v, e)[0, 1]) if len(v) > 1 and v.std() > 0 and e.std() > 0 else 0.0

    def stats(idx: np.ndarray, prefix: str) -> dict[str, float]:
        v, e = values[idx], exact[idx]
        win, loss = e > 0, e < 0
        return {
            f"{prefix}value_sign_acc": float((np.sign(v) == np.sign(e)).mean()),
            # Within each side: the material alone gives the sign, the distance to mate is the hard part.
            f"{prefix}value_corr_win": corr(v[win], e[win]),
            f"{prefix}value_corr_loss": corr(v[loss], e[loss]),
            f"{prefix}value_mae": float(np.abs(v - e).mean()),
        }

    out = stats(np.arange(len(positions)), "")
    for eg, idx in groups.items():
        out.update(stats(np.array(idx), f"{eg}/"))
    return out


def policy_chooser(model: torch.nn.Module, device: torch.device | str = "cpu") -> Chooser:
    """Plays the network's most likely move (no lookahead)."""

    def choose(games: list[Game]) -> list[str]:
        planes = np.stack([g.encode() for g in games])
        logits, _ = run_net(model, planes, np.stack([legal_slots(g) for g in games]), device)
        return [g.legal_moves()[int(np.argmax(row))] for g, row in zip(games, logits)]

    return choose


def lookahead_chooser(
    model: torch.nn.Module, gamma: float, repetition: int = 2, device: torch.device | str = "cpu"
) -> Chooser:
    """Plays the move with the best 1-ply value q(a) = -gamma * V(child) (exact for a terminal child)."""

    def choose(games: list[Game]) -> list[str]:
        return [e.moves[int(np.argmax(e.q))] for e in expand(model, games, gamma, repetition, device)]

    return choose


def thinker_chooser(
    model: torch.nn.Module,
    lines: int | None = None,
    depth: int | None = None,
    repetition: int = 2,
    memory: str = "normal",
    device: torch.device | str = "cpu",
    branch: int = 1,
    wide: bool = False,
) -> Chooser:
    """Plays a ThinkNet's top final-policy move after reading K = `lines` lines of D = `depth` plies
    (default the model's), split on `branch` defender replies, with every child if `wide`. `memory` "none" / "shuffle" are the ablations (see `ThinkNet.read`; a
    shuffle needs at least two games left to swap lines between)."""

    def choose(games: list[Game]) -> list[str]:
        thought = think(model, games, lines, depth, repetition, device, memory, branch, wide)
        return [g.legal_moves()[int(np.argmax(row))] for g, row in zip(games, thought.final_logits)]

    return choose


def mate_test(
    choose: Chooser,
    tb: Tablebase,
    positions: list[tuple[str, str, int]],
    max_plies: int = 200,
    seed: int = 0,
) -> dict[str, float]:
    """Plays every (endgame, FEN, DTM) position, attacker to move, with `choose` against a perfect
    defender (a random move among the tablebase's best). Standard rules: threefold repetition, the
    50-move rule, stalemate and insufficient material are draws, and so is reaching `max_plies`.

    Returns the mate rate and the mean excess length (plies to mate minus the DTM, over the mated
    games), overall and per endgame ("<endgame>/mate_rate")."""
    rng = random.Random(seed)
    games = [Game(fen) for _, fen, _ in positions]
    plies = [0] * len(games)
    mated = [False] * len(games)
    active = list(range(len(games)))
    while active:
        moves = choose([games[i] for i in active])
        still = []
        for i, move in zip(active, moves):
            game = games[i]
            game.make_move(move)
            plies[i] += 1
            if game.is_checkmate():
                mated[i] = True
                continue
            if _drawn(game) or plies[i] >= max_plies:
                continue
            game.make_move(rng.choice(tb.best_moves(game.fen())))
            plies[i] += 1
            if not _drawn(game):
                still.append(i)
        active = still

    groups: dict[str, list[int]] = defaultdict(list)
    for i, (eg, _, _) in enumerate(positions):
        groups[eg].append(i)

    def stats(idx: list[int], prefix: str) -> dict[str, float]:
        won = [i for i in idx if mated[i]]
        excess = [plies[i] - positions[i][2] for i in won]
        return {
            f"{prefix}mate_rate": len(won) / max(len(idx), 1),
            f"{prefix}excess_plies": float(np.mean(excess)) if excess else float("nan"),
        }

    out = stats(list(range(len(positions))), "")
    for eg, idx in groups.items():
        out.update(stats(idx, f"{eg}/"))
    return out


def _drawn(game: Game) -> bool:
    return (
        game.is_stalemate()
        or game.is_insufficient_material()
        or game.is_threefold_repetition()
        or game.is_fifty_move_draw()
    )
