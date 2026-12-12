"""UCI front end for a trained policy network, to play against it in a chess GUI.

    uv run oxidenet-uci runs/<timestamp>/best.pt

There is no search: each move is the network's most likely legal move (or one sampled from its
policy when the Temperature option is above 0), except that a mate in one is always played,
moves that stalemate the opponent are avoided, and, when the value head says the side to move is
winning, so are moves that recreate an earlier position of the game. When winning, a network with a
moves-left head (trained with --moves-left-weight) plays, among the moves the policy rates at least
MOVES_LEFT_MARGIN times its top move, the one it expects to mate soonest. The value head's evaluation of the position is
reported as `info score cp` (or `score mate 1`) before each `bestmove`. Point the GUI at the `oxidenet-uci` script in the
virtual environment (.venv/bin/oxidenet-uci) with the checkpoint as its argument.

For a looped network (--model loopnet), the Iterations option (or --iterations) sets how many times
the refinement block runs per move (default PLAY_ITERATIONS = 1): more iterations, more "thinking", slower moves.

A ThinkNet (docs/brain.md, "ThinkNet: thinking on the board") plays its lines on the board before every move
(`oxidenet.sandbox.thinker.think`) and the move comes from the reader's final policy, its value from the
reader's final value; the filters above apply to them as to any network. Options Lines (K), Depth (D),
Branch (B) and Wide (--lines, --depth, --branch, --wide; default the model's K and D, B = 1, not wide).
--memory none / shuffle are the ablations (the reader without the lines, or with another position's);
--memory prior plays the prior alone, without thinking.
--fresh-reader wraps a LoopNet checkpoint in a ThinkNet with a new reader (`thinknet_from_loopnet`): its
policy is the LoopNet's, its value head untrained.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
import torch

from oxidenet.game import STARTING_FEN, Game
from oxidenet.models import (
    MLP,
    ThinkNet,
    build_model,
    expected_score,
    moves_left_plies,
    thinknet_from_loopnet,
)

ENGINE_NAME = "OxideNET"
ENGINE_AUTHOR = "Alexandre Chartrand"

# Expected score (P(win) - P(loss)) above which the side to move counts as winning and avoids
# repeating positions: about +2.8 pawns with `centipawns`.
WINNING_SCORE = 0.5

# When winning, the moves-left head picks among the moves whose policy probability is at least this
# fraction of the top move's (0: off).
MOVES_LEFT_MARGIN = 0.5

# Looped networks: refinement iterations per move when playing or evaluating, whatever the training
# maximum was (iteration 1 scores as well as 2-8 on puzzles and is the fastest; see docs/results.md).
PLAY_ITERATIONS = 1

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


def load_model(path: Path, device: torch.device | str = "cpu", fresh_reader: bool = False) -> torch.nn.Module:
    """The network stored in a training checkpoint, in eval mode. A LoopNet is rebuilt from the run's
    saved settings and runs PLAY_ITERATIONS iterations (with `fresh_reader`, it becomes the prior of a
    ThinkNet with a new reader); a ThinkNet is rebuilt from its run's settings; an MLP's layer sizes are
    read from the weights."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state, args = ckpt["model"], ckpt.get("args", {})
    if fresh_reader:
        if args.get("model") != "loopnet":
            raise ValueError(f"--fresh-reader needs a LoopNet checkpoint, {path} is {args.get('model', 'mlp')!r}")
        torch.manual_seed(0)
        model, _ = thinknet_from_loopnet(args, state, prior_iterations=PLAY_ITERATIONS)
        return model.to(device).eval()
    if args.get("model") == "thinknet":
        model = build_model(args)
        model.load_state_dict(state)
        return model.to(device).eval()
    if args.get("model") == "loopnet":
        model = build_model(args)
        model.load_state_dict(state)
        model.iterations = PLAY_ITERATIONS
        return model.to(device).eval()
    if "value.0.weight" not in state:
        raise ValueError(f"{path} was saved before the value head was added: retrain it")
    trunk = [k for k in state if k.startswith("trunk.") and k.endswith(".weight")]
    model = MLP(
        hidden=state["policy.weight"].shape[1],
        depth=len(trunk),
        value_hidden=state["value.0.weight"].shape[0],
        moves_left="moves_left.weight" in state,
    )
    model.load_state_dict(state)
    return model.to(device).eval()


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
            from oxidenet.sandbox.thinker import think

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


def parse_position(tokens: list[str]) -> tuple[str, list[str]]:
    """FEN and moves of a `position` command's arguments: `startpos | fen <fen>` then optionally `moves ...`."""
    moves: list[str] = []
    if "moves" in tokens:
        i = tokens.index("moves")
        tokens, moves = tokens[:i], tokens[i + 1 :]
    if tokens[:1] == ["startpos"]:
        return STARTING_FEN, moves
    if tokens[:1] == ["fen"]:
        return " ".join(tokens[1:]), moves
    raise ValueError(f"bad position command: {' '.join(tokens)}")


def uci_loop(engine: Engine, inp: TextIO = sys.stdin, out: TextIO = sys.stdout) -> None:
    def send(line: str) -> None:
        print(line, file=out, flush=True)

    for line in inp:
        tokens = line.split()
        if not tokens:
            continue
        cmd, args = tokens[0], tokens[1:]
        if cmd == "uci":
            send(f"id name {ENGINE_NAME}")
            send(f"id author {ENGINE_AUTHOR}")
            send("option name Temperature type string default 0")
            if hasattr(engine.model, "iterations"):
                send(f"option name Iterations type spin default {engine.model.iterations} min 0 max 64")
            if isinstance(engine.model, ThinkNet):
                o, m = engine.think_options, engine.model
                send(f"option name Lines type spin default {m.lines if o.lines is None else o.lines} min 0 max 64")
                send(f"option name Depth type spin default {m.depth if o.depth is None else o.depth} min 0 max 64")
                send(f"option name Branch type spin default {o.branch} min 1 max 16")
                send(f"option name Wide type check default {str(o.wide).lower()}")
            send("uciok")
        elif cmd == "isready":
            send("readyok")
        elif cmd == "ucinewgame":
            engine.set_position(STARTING_FEN, [])
        elif cmd == "setoption":
            # setoption name <name> value <value>
            if "value" in args:
                i = args.index("value")
                name, value = " ".join(args[1:i]), " ".join(args[i + 1 :])
                if name.lower() == "temperature":
                    try:
                        engine.temperature = max(0.0, float(value))
                    except ValueError:
                        send(f"info string bad Temperature: {value}")
                elif name.lower() == "iterations" and hasattr(engine.model, "iterations"):
                    try:
                        engine.model.iterations = max(0, int(value))
                    except ValueError:
                        send(f"info string bad Iterations: {value}")
                elif name.lower() in ("lines", "depth", "branch") and isinstance(engine.model, ThinkNet):
                    try:
                        setattr(
                            engine.think_options, name.lower(), max(1 if name.lower() == "branch" else 0, int(value))
                        )
                    except ValueError:
                        send(f"info string bad {name}: {value}")
                elif name.lower() == "wide" and isinstance(engine.model, ThinkNet):
                    engine.think_options.wide = value.lower() == "true"
        elif cmd == "position":
            try:
                engine.set_position(*parse_position(args))
            except ValueError as e:
                send(f"info string {e}")
        elif cmd == "go":
            # Time controls and depth are ignored: the move comes from one forward pass (one think for a
            # ThinkNet).
            move, score = engine.think()
            if move is None:
                send("bestmove 0000")
            else:
                send(f"info depth 1 score {score} pv {move}")
                send(f"bestmove {move}")
        elif cmd == "quit":
            return
        # "stop" and "ponderhit" need nothing (go answers at once); other commands are ignored.


def add_think_arguments(p: argparse.ArgumentParser) -> None:
    """The ThinkNet options shared by the UCI engine and the puzzle evaluation."""
    t = p.add_argument_group("ThinkNet")
    t.add_argument("--lines", type=int, default=None, help="root lines K (default: the model's)")
    t.add_argument("--depth", type=int, default=None, help="plies per line D (default: the model's)")
    t.add_argument("--branch", type=int, default=1, help="opponent replies B at ply 2 (K x B lines)")
    t.add_argument("--wide", action="store_true", help="the reader also sees every legal move's child")
    t.add_argument(
        "--memory",
        choices=["normal", "none", "shuffle", "prior"],
        default="normal",
        help="ablations: none, shuffle; prior: the prior alone, no thinking",
    )
    t.add_argument(
        "--fresh-reader",
        action="store_true",
        help="wrap a LoopNet checkpoint in a ThinkNet with a new reader (policy identical to the LoopNet's)",
    )


def think_options(args: argparse.Namespace) -> ThinkOptions:
    return ThinkOptions(args.lines, args.depth, args.branch, args.wide, args.memory)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="training checkpoint (best.pt or last.pt)")
    p.add_argument("--temperature", type=float, default=0.0, help="sample moves at this temperature (0: best move)")
    p.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--iterations", type=int, default=None, help="looped networks: refinement iterations per move (default: 1)"
    )
    add_think_arguments(p)
    args = p.parse_args(argv)

    torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint, args.device, args.fresh_reader)
    if args.iterations is not None and hasattr(model, "iterations"):
        model.iterations = max(0, args.iterations)
    engine = Engine(model, args.device, temperature=args.temperature, think_options=think_options(args))
    uci_loop(engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())
