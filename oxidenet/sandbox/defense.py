"""How well a sandbox network's prior defends, at the positions ThinkNet's lines reach at ply 2: from
random attacker-to-move positions, each of the prior's top-K attacker moves is played, then the
defender's replies are ranked by the prior and compared with the tablebase.

    uv run python -m oxidenet.sandbox.defense runs/sandbox/<run>/gen-020.pt --lines 4

Reports, per endgame: how often the defender's best reply (longest mate, from the tablebase) is the
prior's top 1, in its top 2 / 3 / 4, and the plies of mate the top-1 reply gives away on average
(0 for a perfect defender). If top 1 is already the best reply nearly always, branching on the
defender's replies can't make the lines much more truthful.
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from oxidenet._core import Tablebase
from oxidenet.game import Game
from oxidenet.models import build_model
from oxidenet.thinking.expand import legal_slots, run_net

from .positions import random_positions

TOPS = (1, 2, 3, 4)


def defender_stats(
    model: torch.nn.Module,
    tb: Tablebase,
    positions: list[tuple[str, str]],
    lines: int,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """The stats above over (endgame, FEN) attacker-to-move roots, overall and per endgame."""
    roots = [Game(fen) for _, fen in positions]
    root_logits, _ = run_net(
        model, np.stack([g.encode() for g in roots]), np.stack([legal_slots(g) for g in roots]), device
    )
    nodes: list[tuple[str, Game]] = []
    for (eg, _), game, logits in zip(positions, roots, root_logits):
        moves = game.legal_moves()
        for m in np.argsort(-logits[: len(moves)], kind="stable")[:lines]:
            child = game.copy()
            child.make_move(moves[m])
            if child.legal_moves() and not child.is_checkmate():
                nodes.append((eg, child))
    logits, _ = run_net(
        model, np.stack([g.encode() for _, g in nodes]), np.stack([legal_slots(g) for _, g in nodes]), device
    )

    rows: dict[str, list[tuple[int, int]]] = defaultdict(list)  # (rank of the best reply, plies lost by top 1)
    for (eg, node), row in zip(nodes, logits):
        moves = node.legal_moves()
        dtms = []
        for move in moves:
            node.make_move(move)
            dtm = tb.probe_dtm(node.fen())  # attacker to move: mates in dtm plies (None: draw)
            node.unmake_move()
            dtms.append(10_000 if dtm is None else dtm)  # a draw is the best defence
        dtms = np.array(dtms)
        order = np.argsort(-row[: len(moves)], kind="stable")
        best = dtms.max()
        rank = int(np.nonzero(dtms[order] == best)[0][0]) + 1
        lost = int(best - dtms[order[0]]) if best < 10_000 else 0
        rows[eg].append((rank, lost))
        rows["all"].append((rank, lost))

    out: dict[str, float] = {}
    for eg, vals in rows.items():
        ranks = np.array([r for r, _ in vals])
        for k in TOPS:
            out[f"{eg}/best_in_top{k}"] = float((ranks <= k).mean())
        out[f"{eg}/plies_lost_top1"] = float(np.mean([lost for _, lost in vals]))
        out[f"{eg}/positions"] = len(vals)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--tablebases", default="data/tablebases")
    p.add_argument("--endgames", default=None, help="default: the run's")
    p.add_argument("--lines", type=int, default=4, help="attacker moves K played from each root")
    p.add_argument("--positions", type=int, default=200, help="roots per endgame")
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model = build_model(ckpt["args"]).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tb = Tablebase(args.tablebases)
    endgames = (args.endgames or ckpt["args"]["endgames"]).split(",")
    rng = random.Random(12345)
    positions = [
        (eg, fen) for eg in endgames for fen, _ in random_positions(tb, eg, args.positions, rng, attacker_to_move=True)
    ]
    stats = defender_stats(model, tb, positions, args.lines, args.device)

    print("| | positions | " + " | ".join(f"best in top {k}" for k in TOPS) + " | plies lost by top 1 |")
    print("|---" * (len(TOPS) + 3) + "|")
    for eg in [*endgames, "all"]:
        cells = [eg, str(int(stats[f"{eg}/positions"]))]
        cells += [f"{stats[f'{eg}/best_in_top{k}']:.0%}" for k in TOPS]
        cells.append(f"{stats[f'{eg}/plies_lost_top1']:.1f}")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
