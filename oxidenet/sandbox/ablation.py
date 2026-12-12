"""Checking that a sandbox ThinkNet thinks (docs/brain.md, "Checking that it thinks"): mate-in-n solved vs the
line depth D, with the memory as is, dropped ("none") or taken from another position ("shuffle").

    uv run python -m oxidenet.sandbox.ablation runs/sandbox/<run>/gen-020.pt --depths 0,1,2,4,8

A mate in n is solved when the thinker, playing the attacker against a perfect tablebase defender, mates
in at most 2n - 1 plies (the DTM). Also reports the plain mate test (any length up to --max-plies) on
random positions. If the reader ignores its lines, every row looks the same: the LoopNet trap.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from oxidenet._core import Tablebase
from oxidenet.models import ThinkNet, build_model

from .evaluate import mate_test, policy_chooser, thinker_chooser
from .positions import random_positions


def positions_at_dtm(
    tb: Tablebase, endgame: str, dtm: int, count: int, rng: random.Random
) -> list[tuple[str, str, int]]:
    """`count` (endgame, FEN, DTM) positions, attacker to move, mating in exactly `dtm` plies."""
    out: list[tuple[str, str, int]] = []
    while len(out) < count:
        fen, d = random_positions(tb, endgame, 1, rng, attacker_to_move=True, max_dtm=dtm)[0]
        if d == dtm:
            out.append((endgame, fen, d))
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--tablebases", default="data/tablebases")
    p.add_argument("--endgames", default=None, help="default: the run's")
    p.add_argument("--lines", type=int, default=None, help="K (default: the run's)")
    p.add_argument("--branch", type=int, default=None, help="defender replies at ply 2 (default: the run's)")
    p.add_argument("--depths", default="0,1,2,4,8", help="comma-separated line depths D")
    p.add_argument("--memory", default="normal,none,shuffle", help="comma-separated memory modes")
    p.add_argument("--mate-in", default="1,2,3,4,5", help="comma-separated n (moves) for mate-in-n positions")
    p.add_argument("--positions", type=int, default=30, help="positions per endgame and per n")
    p.add_argument("--mate-positions", type=int, default=50, help="random mate-test positions per endgame")
    p.add_argument("--max-plies", type=int, default=200)
    p.add_argument("--out", type=Path, default=None, help="also write the rows as JSON lines here")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    run = ckpt["args"]
    model = build_model(run).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    if not isinstance(model, ThinkNet):
        raise SystemExit(f"{args.checkpoint} is not a ThinkNet")
    tb = Tablebase(args.tablebases)
    endgames = (args.endgames or run["endgames"]).split(",")
    repetition = run.get("repetition", 2)
    lines = args.lines if args.lines is not None else model.lines
    branch = args.branch if args.branch is not None else run.get("branch", 1)
    wide = run.get("wide", False)

    rng = random.Random(12345)
    mate_in = [int(n) for n in args.mate_in.split(",")]
    puzzles = {
        n: [x for eg in endgames for x in positions_at_dtm(tb, eg, 2 * n - 1, args.positions, rng)] for n in mate_in
    }
    mate_set = [
        (eg, f, d)
        for eg in endgames
        for f, d in random_positions(tb, eg, args.mate_positions, rng, attacker_to_move=True)
    ]

    def evaluate(name: str, chooser) -> dict:
        row: dict = {"name": name}
        for n, positions in puzzles.items():
            row[f"mate_in_{n}"] = mate_test(chooser, tb, positions, max_plies=2 * n - 1, seed=args.seed)["mate_rate"]
        result = mate_test(chooser, tb, mate_set, args.max_plies, seed=args.seed)
        row["mate_rate"], row["excess_plies"] = result["mate_rate"], result["excess_plies"]
        return row

    rows = [evaluate("prior", policy_chooser(model, args.device))]
    for memory in args.memory.split(","):
        for depth in (int(d) for d in args.depths.split(",")):
            chooser = thinker_chooser(model, lines, depth, repetition, memory, args.device, branch, wide)
            rows.append(evaluate(f"K={lines} B={branch} D={depth} {memory}", chooser))
            print(_fmt(rows[-1]), flush=True)

    header = ["", *(f"mate in {n}" for n in mate_in), "mate rate", "excess"]
    print("\n| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for row in rows:
        cells = [row["name"], *(f"{row[f'mate_in_{n}']:.0%}" for n in mate_in), f"{row['mate_rate']:.0%}"]
        cells.append(f"+{row['excess_plies']:.1f}" if row["excess_plies"] == row["excess_plies"] else "-")
        print("| " + " | ".join(cells) + " |")
    if args.out:
        args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _fmt(row: dict) -> str:
    return row["name"] + ": " + ", ".join(f"{k} {v:.2f}" for k, v in row.items() if k != "name")


if __name__ == "__main__":
    main()
