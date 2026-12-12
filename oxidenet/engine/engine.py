"""Choosing moves with a trained network.

There is no search: each move is the network's most likely legal move (or one sampled from its policy at a
temperature above 0), except that a mate in one is always played, moves that stalemate the opponent are
avoided, and, when the value head says the side to move is winning, so are moves that recreate an earlier
position of the game. When winning, a network with a moves-left head plays, among the moves the policy rates
at least MOVES_LEFT_MARGIN times its top move, the one it expects to mate soonest.

A ThinkNet (docs/brain.md, "ThinkNet: thinking on the board") plays its lines on the board before every move
(`thinking.lines.think`): the move comes from the reader's final policy and its value from the reader's final
value; the filters above apply to them as to any network.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from oxidenet.game import Game
from oxidenet.models import ThinkNet, expected_score, moves_left_plies
from oxidenet.thinking.lines import think

# Expected score (P(win) - P(loss)) above which the side to move counts as winning and avoids
# repeating positions: about +2.8 pawns with `centipawns`.
WINNING_SCORE = 0.5

# When winning, the moves-left head picks among the moves whose policy probability is at least this
# fraction of the top move's (0: off).
MOVES_LEFT_MARGIN = 0.5

# ThinkNet lines: a position already seen (in the game or the line) ends the line as a draw, as in
# self-play training (twofold repetition).
LINE_REPETITION = 2


@dataclass
class ThinkOptions:
    """How a ThinkNet thinks before a move: K = `lines` root lines of D = `depth` plies (None: the
    model's), split on `branch` opponent replies at ply 2, with every legal move's child if `wide`;
    `memory` "normal", the ablations "none" / "shuffle", or "prior": no thinking, the prior alone."""

    lines: int | None = None
    depth: int | None = None
    branch: int = 1
    wide: bool = False
    memory: str = "normal"


def centipawns(q: float) -> int:
    """Expected score in [-1, 1] as centipawns, with Leela Chess Zero's mapping (q = 0.5 is about 1.3 pawns)."""
    q = max(-0.999, min(0.999, q))
    return round(290 * math.tan(1.55 * q))


class Engine:
    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device | str = "cpu",
        temperature: float = 0.0,
        moves_left_margin: float = MOVES_LEFT_MARGIN,
        think_options: ThinkOptions | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.temperature = temperature
        self.moves_left_margin = moves_left_margin
        self.think_options = think_options or ThinkOptions()
        self.game = Game()

    def set_position(self, fen: str, moves: list[str]) -> None:
        self.game = Game(fen)
        for move in moves:
            self.game.make_move(move)

    def check_moves(self, moves: list[str], game: Game | None = None) -> tuple[str | None, list[bool], list[bool]]:
        """(a move among `moves` that mates at once or None, whether each move stalemates the
        opponent, whether each move recreates a position already seen in the game) in `game`
        (default the engine's)."""
        game = self.game if game is None else game
        stalemates, repeats = [], []
        for move in moves:
            game.make_move(move)
            mate, stalemate = game.is_checkmate(), game.is_stalemate()
            repeat = game.repetition_count() > 0
            game.unmake_move()
            if mate:
                return move, [], []
            stalemates.append(stalemate)
            repeats.append(repeat)
        return None, stalemates, repeats

    def think(self) -> tuple[str | None, str]:
        """`choose` for the engine's game."""
        return self.choose([self.game])[0]

    @torch.inference_mode()
    def evaluate(self, games: list[Game]) -> list[tuple[torch.Tensor, float, torch.Tensor | None]]:
        """Per game: (logits of its legal moves, aligned with legal_moves(); expected score for the side to
        move; moves-left logits of the legal moves or None). A ThinkNet thinks first (`think_options`)
        and gives its final policy and value; other networks give their policy and value heads."""
        if isinstance(self.model, ThinkNet) and self.think_options.memory != "prior":
            o = self.think_options
            thought = think(
                self.model, games, o.lines, o.depth, LINE_REPETITION, self.device, o.memory, o.branch, o.wide
            )
            return [
                (
                    torch.from_numpy(thought.final_logits[g, : len(game.legal_moves())]).to(self.device),
                    float(thought.final_value[g]),
                    None,
                )
                for g, game in enumerate(games)
            ]
        x = torch.from_numpy(np.stack([g.encode() for g in games])).to(self.device).float()
        legal = torch.from_numpy(np.stack([g.legal_mask() for g in games])).to(self.device)
        policy, value, moves_left = self.model(x, legal)
        out = []
        for g, game in enumerate(games):
            indices = game.legal_move_indices()
            left = None if moves_left is None else moves_left[g, indices]
            out.append((policy[g, indices], float(expected_score(value[g])), left))
        return out

    @torch.inference_mode()
    def choose(self, games: list[Game]) -> list[tuple[str | None, str]]:
        """Per game, with one batched network call (one think for a ThinkNet): (move to play or None if
        the side to move has no legal move, UCI score for the side to move: `cp <centipawns>` from the
        value, or `mate 1`).

        A mate in one is always played. Moves that stalemate the opponent are only played when every
        legal move does. When the value says the side to move is winning, moves that recreate
        an earlier position are only played when every remaining move does (this breaks the cycles
        a deterministic policy falls into in won endgames), and, with a moves-left head and temperature
        0, the move expected to mate soonest is played among those the policy rates at least
        `moves_left_margin` times its top move. Otherwise the move comes from the policy."""
        out: list[tuple[str | None, str] | None] = [None] * len(games)
        pending = []
        for g, game in enumerate(games):
            moves = game.legal_moves()
            mate, stalemates, repeats = self.check_moves(moves, game)
            if mate is not None:
                out[g] = (mate, "mate 1")
            else:
                pending.append((g, game, moves, stalemates, repeats))
        if pending:
            evaluated = self.evaluate([game for _, game, *_ in pending])
            for (g, game, moves, stalemates, repeats), (logits, q, moves_left) in zip(pending, evaluated):
                out[g] = self._pick(moves, stalemates, repeats, logits, q, moves_left)
        return out  # type: ignore[return-value]

    def _pick(
        self,
        moves: list[str],
        stalemates: list[bool],
        repeats: list[bool],
        logits: torch.Tensor,
        q: float,
        moves_left: torch.Tensor | None,
    ) -> tuple[str | None, str]:
        score = f"cp {centipawns(q)}"
        if not moves:
            return None, score
        banned = stalemates if not all(stalemates) else [False] * len(moves)
        if q > WINNING_SCORE:
            avoid = [b or r for b, r in zip(banned, repeats)]
            if not all(avoid):
                banned = avoid
        logits = logits.masked_fill(torch.tensor(banned, device=logits.device), float("-inf"))
        if self.temperature > 0:
            i = int(torch.multinomial(torch.softmax(logits / self.temperature, 0), 1))
        elif moves_left is not None and q > WINNING_SCORE and self.moves_left_margin > 0:
            # Candidates: log p >= log p_top + log(margin); the fastest predicted mate among them.
            candidates = logits >= logits.max() + math.log(self.moves_left_margin)
            plies = moves_left_plies(moves_left).masked_fill(~candidates, float("inf"))
            i = int(plies.argmin())
        else:
            i = int(logits.argmax())
        return moves[i], score
