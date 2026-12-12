"""Batched self-play: many games at once, one network call per ply for the whole batch.

Every ply, each running game is expanded (`thinking.expand`): the values of its legal moves feed the 1-ply
policy target and the `max` value target, and the network's policy and value at the child that is played
serve the next ply, which needs no extra call.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from oxidenet.game import Game
from oxidenet.thinking.expand import expand, legal_slots, run_net
from oxidenet.thinking.lines import think as run_thinker
from oxidenet.thinking.samples import Position, Trajectory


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
