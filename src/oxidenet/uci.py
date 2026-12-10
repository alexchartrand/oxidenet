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
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import TextIO

import torch

from oxidenet.game import STARTING_FEN, Game
from oxidenet.models import MLP, build_model, expected_score, moves_left_plies

ENGINE_NAME = "OxideNET"
ENGINE_AUTHOR = "Alexandre Chartrand"

# Expected score (P(win) - P(loss)) above which the side to move counts as winning and avoids
# repeating positions: about +2.8 pawns with `centipawns`.
WINNING_SCORE = 0.5

# When winning, the moves-left head picks among the moves whose policy probability is at least this
# fraction of the top move's (0: off).
MOVES_LEFT_MARGIN = 0.5

# Looped networks: refinement iterations per move when playing or evaluating, whatever the training
# maximum was (iteration 1 scores as well as 2-8 on puzzles and is the fastest; see results.md).
PLAY_ITERATIONS = 1


def load_model(path: Path, device: torch.device | str = "cpu") -> torch.nn.Module:
    """The network stored in a training checkpoint, in eval mode. A LoopNet is rebuilt from the run's
    saved settings and runs PLAY_ITERATIONS iterations; an MLP's layer sizes are read from the weights."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state, args = ckpt["model"], ckpt.get("args", {})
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
    ) -> None:
        self.model = model
        self.device = device
        self.temperature = temperature
        self.moves_left_margin = moves_left_margin
        self.game = Game()

    def set_position(self, fen: str, moves: list[str]) -> None:
        self.game = Game(fen)
        for move in moves:
            self.game.make_move(move)

    def check_moves(self, moves: list[str]) -> tuple[str | None, list[bool], list[bool]]:
        """(a move among `moves` that mates at once or None, whether each move stalemates the
        opponent, whether each move recreates a position already seen in the game)."""
        stalemates, repeats = [], []
        for move in moves:
            self.game.make_move(move)
            mate, stalemate = self.game.is_checkmate(), self.game.is_stalemate()
            repeat = self.game.repetition_count() > 0
            self.game.unmake_move()
            if mate:
                return move, [], []
            stalemates.append(stalemate)
            repeats.append(repeat)
        return None, stalemates, repeats

    @torch.inference_mode()
    def think(self) -> tuple[str | None, str]:
        """(move to play or None if the side to move has no legal move, UCI score for the side to
        move: `cp <centipawns>` from the value head, or `mate 1`).

        A mate in one is always played. Moves that stalemate the opponent are only played when every
        legal move does. When the value head says the side to move is winning, moves that recreate
        an earlier position are only played when every remaining move does (this breaks the cycles
        a deterministic policy falls into in won endgames), and, with a moves-left head and temperature
        0, the move expected to mate soonest is played among those the policy rates at least
        `moves_left_margin` times its top move. Otherwise the move comes from the policy."""
        moves = self.game.legal_moves()
        mate, stalemates, repeats = self.check_moves(moves)
        if mate is not None:
            return mate, "mate 1"
        x = torch.from_numpy(self.game.encode()).to(self.device).float().unsqueeze(0)
        legal = torch.from_numpy(self.game.legal_mask()).to(self.device).unsqueeze(0)
        policy, value, moves_left = self.model(x, legal)
        q = float(expected_score(value[0]))
        score = f"cp {centipawns(q)}"
        if not moves:
            return None, score
        banned = stalemates if not all(stalemates) else [False] * len(moves)
        if q > WINNING_SCORE:
            avoid = [b or r for b, r in zip(banned, repeats)]
            if not all(avoid):
                banned = avoid
        indices = self.game.legal_move_indices()
        logits = policy[0, indices].masked_fill(torch.tensor(banned, device=self.device), float("-inf"))
        if self.temperature > 0:
            i = int(torch.multinomial(torch.softmax(logits / self.temperature, 0), 1))
        elif moves_left is not None and q > WINNING_SCORE and self.moves_left_margin > 0:
            # Candidates: log p >= log p_top + log(margin); the fastest predicted mate among them.
            candidates = logits >= logits.max() + math.log(self.moves_left_margin)
            plies = moves_left_plies(moves_left[0, indices]).masked_fill(~candidates, float("inf"))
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
        elif cmd == "position":
            try:
                engine.set_position(*parse_position(args))
            except ValueError as e:
                send(f"info string {e}")
        elif cmd == "go":
            # Time controls and depth are ignored: the move comes from a single forward pass.
            move, score = engine.think()
            if move is None:
                send("bestmove 0000")
            else:
                send(f"info depth 1 score {score} pv {move}")
                send(f"bestmove {move}")
        elif cmd == "quit":
            return
        # "stop" and "ponderhit" need nothing (go answers at once); other commands are ignored.


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="training checkpoint (best.pt or last.pt)")
    p.add_argument("--temperature", type=float, default=0.0, help="sample moves at this temperature (0: best move)")
    p.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    p.add_argument(
        "--iterations", type=int, default=None, help="looped networks: refinement iterations per move (default: 1)"
    )
    args = p.parse_args(argv)

    torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint)
    if args.iterations is not None and hasattr(model, "iterations"):
        model.iterations = max(0, args.iterations)
    engine = Engine(model, temperature=args.temperature)
    uci_loop(engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())
