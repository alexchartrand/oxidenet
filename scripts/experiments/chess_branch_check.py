"""Branching in real chess, against Stockfish: does the lines' backup target (docs/results.md, "Why branching
helps in training") behave as in the endgame sandbox, and does adaptive branching pay?

    uv run --with chess python scripts/experiments/chess_branch_check.py runs/best.pt <stockfish> <games.pgn>... \
        --positions 4000 --workers 60 --device cuda --out chess_branch.json

Roots are random positions (ply >= 12, game not over) from the PGNs. The LoopNet prior plays the lines as
ThinkNet does: its top-K = 4 root moves, then at ply 1 the opponent's reply (branch b = the prior's
reply of rank b, b < 4, plus Stockfish's best reply as a reference line), then the prior's top move to
D = 4 plies; the line's end is scored by the LoopNet value head (exact at a mate or draw). No discount.

Two parts, split by how the side that moves stands (Stockfish's expected score E = W - L for it:
better >= 0.3, worse <= -0.3, else balanced):

1. The opponent's reply inside the lines: is Stockfish's best reply in the prior's top 1 / 2 / 3 / 4,
   how much expected score the prior's top reply gives away (regret), and the regret of the best reply
   among the prior's top B (what branching on B replies covers), fixed and adaptive.
2. The backup target with fixed B = 1..4 and adaptive B: q(a) = min over the branches of the line ends,
   z = max over the moves (1-ply q for moves without lines). Calibration-free scores: the rank
   correlation of z with Stockfish's E at the root, the Stockfish regret of the target's argmax move,
   and the bias of q against the reference line (the same evaluator, Stockfish's reply at ply 1).

Softer backups: "mean2" / "mean4" / "meanmass", the prior-weighted mean of the line ends over the top 2,
top 4 or the "mass" replies; "gap0.1" / "gap0.2", the top reply's line unless another of the top 4 ends
more than 0.1 / 0.2 lower for the root side (then the min). --out also keeps every root's raw data
(line ends per branch, reply probabilities, Stockfish values) under "raw".

Adaptive rules on the prior's reply probabilities p_0 >= p_1 >= ...: "ratio": every reply with
p_b >= 0.25 p_0; "mass": the fewest replies with cumulative probability >= 0.8; both capped at 4.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

K, D, BMAX = 4, 4, 4
GOOD = 0.05  # a reply within this expected score of the best counts as good
ADAPTIVE = {
    "ratio": lambda p: int(np.sum(p[:BMAX] >= 0.25 * p[0])),
    "mass": lambda p: int(min(BMAX, np.searchsorted(np.cumsum(p), 0.8) + 1)),
}


def bucket(e: float) -> str:
    return "better" if e >= 0.3 else "worse" if e <= -0.3 else "balanced"


# Stockfish workers.

_engine: chess.engine.SimpleEngine | None = None


def _init(path: str) -> None:
    global _engine
    _engine = chess.engine.SimpleEngine.popen_uci(path)
    _engine.configure({"Threads": 1, "Hash": 64, "UCI_ShowWDL": True})


def _e(info: dict, board: chess.Board) -> float:
    """Expected score W - L for the side to move at `board`."""
    wdl = info.get("wdl")
    w = wdl.relative if wdl is not None else info["score"].relative.wdl(model="sf", ply=board.ply())
    return 2.0 * w.expectation() - 1.0


def _sf_root(job: tuple) -> dict:
    """job: (fen, [(root move, [prior's top replies])], nodes)."""
    fen, moves, nodes = job
    board = chess.Board(fen)
    root = _engine.analyse(board, chess.engine.Limit(nodes=nodes["root"]))
    out = {"E": _e(root, board), "best": root["pv"][0].uci(), "children": {}}
    for move, replies in moves:
        child = board.copy()
        child.push_uci(move)
        if child.is_game_over(claim_draw=False):
            continue
        infos = _engine.analyse(child, chess.engine.Limit(nodes=nodes["child"]), multipv=8)
        scores = {i["pv"][0].uci(): _e(i, child) for i in infos if "pv" in i}  # the replier's POV
        for r in replies:
            if r not in scores:
                info = _engine.analyse(
                    child, chess.engine.Limit(nodes=nodes["reply"]), root_moves=[chess.Move.from_uci(r)]
                )
                scores[r] = _e(info, child)
        best = max(scores.values())
        out["children"][move] = {
            "E": best,  # the replier's expected score at the child
            "best": max(scores, key=scores.get),
            "scores": scores,
            "good": int(sum(s >= best - GOOD for s in scores.values())),
        }
    return out


def _sf_move(job: tuple) -> tuple[int, str, float]:
    """The root side's expected score after root move `move` (for argmax moves outside the top K)."""
    i, fen, move, nodes = job
    board = chess.Board(fen)
    info = _engine.analyse(board, chess.engine.Limit(nodes=nodes), root_moves=[chess.Move.from_uci(move)])
    return i, move, _e(info, board)


# Positions.


def sample_positions(pgns: list[Path], n: int, rng: random.Random) -> list[str]:
    fens = []
    for path in pgns:
        with open(path) as f:
            while (game := chess.pgn.read_game(f)) is not None:
                board = game.board()
                for ply, move in enumerate(game.mainline_moves()):
                    board.push(move)
                    if ply + 1 >= 12 and not board.is_game_over(claim_draw=False):
                        fens.append(board.fen())
    rng.shuffle(fens)
    return fens[:n]


# Network side.


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("stockfish")
    p.add_argument("pgns", type=Path, nargs="+")
    p.add_argument("--positions", type=int, default=4000)
    p.add_argument("--root-nodes", type=int, default=500_000)
    p.add_argument("--child-nodes", type=int, default=1_000_000, help="MultiPV 8 at each child")
    p.add_argument("--reply-nodes", type=int, default=300_000, help="a prior reply outside Stockfish's top 8")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    from oxidenet.checkpoint import load_model
    from oxidenet.game import Game
    from oxidenet.thinking.expand import expand, legal_slots, run_net, terminal_value

    rng = random.Random(args.seed)
    fens = sample_positions(args.pgns, args.positions, rng)
    print(f"{len(fens)} roots", flush=True)
    model = load_model(args.checkpoint, args.device)
    games = [Game(f) for f in fens]

    # Prior at the roots and at every child (the reply ranking), 1-ply q of every move.
    exps = []
    for s in range(0, len(games), 256):
        exps += expand(model, games[s : s + 256], 1.0, 2, args.device)
    root_logits, _ = run_net(
        model, np.stack([g.encode() for g in games]), np.stack([legal_slots(g) for g in games]), args.device
    )
    plan = []  # per root: [(root move index, move, reply ucis by prior rank, reply probs)]
    for g, (game, e) in enumerate(zip(games, exps)):
        order = np.argsort(-root_logits[g][: len(e.moves)], kind="stable")[:K]
        rows = []
        for m in order:
            if e.terminal[m]:
                continue
            child = game.copy()
            child.make_move(e.moves[m])
            replies = child.legal_moves()
            logits = e.child_logits[m][: len(replies)]
            prob = np.exp(logits - logits.max())
            prob /= prob.sum()
            rank = np.argsort(-prob, kind="stable")
            rows.append((int(m), e.moves[m], [replies[r] for r in rank[:BMAX]], prob[rank[:BMAX]].tolist()))
        plan.append(rows)

    # Stockfish at the roots and the children.
    nodes = {"root": args.root_nodes, "child": args.child_nodes, "reply": args.reply_nodes}
    with mp.get_context("spawn").Pool(args.workers, _init, (args.stockfish,)) as pool:
        sf = []
        jobs = [(f, [(mv, rep) for _, mv, rep, _ in rows], nodes) for f, rows in zip(fens, plan)]
        for i, r in enumerate(pool.imap(_sf_root, jobs, chunksize=4)):
            sf.append(r)
            if (i + 1) % 500 == 0:
                print(f"stockfish {i + 1}/{len(jobs)}", flush=True)

        # Lines: each (root, root move, branch), branches = the prior's top-4 replies + Stockfish's best.
        lines = []  # (root g, root move index, branch key, Game at ply 1)
        for g, rows in enumerate(plan):
            for m, mv, replies, _ in rows:
                if mv not in sf[g]["children"]:
                    continue
                keys = [*list(enumerate(replies)), ("sf", sf[g]["children"][mv]["best"])]
                for key, r in keys:
                    line = games[g].copy()
                    line.make_move(mv)
                    line.make_move(r)
                    lines.append((g, m, key, line))
        end = np.full(len(lines), np.nan)
        live = []
        for i, (*_, line) in enumerate(lines):
            v = terminal_value(line, 2)  # ply 1: the root side to move
            if v is None:
                live.append(i)
            else:
                end[i] = v
        for j in (2, 3):
            if not live:
                break
            logits, values = run_net(
                model,
                np.stack([lines[i][3].encode() for i in live]),
                np.stack([legal_slots(lines[i][3]) for i in live]),
                args.device,
            )
            nxt = []
            for row, i in enumerate(live):
                line = lines[i][3]
                line.make_move(line.legal_moves()[int(np.argmax(logits[row]))])
                v = terminal_value(line, 2)
                sign = -1.0 if j == 2 else 1.0  # ply 2: the opponent to move; ply 3: the root side
                if v is None:
                    nxt.append(i)
                else:
                    end[i] = sign * v
            live = nxt
        if live:
            _, values = run_net(
                model,
                np.stack([lines[i][3].encode() for i in live]),
                np.stack([legal_slots(lines[i][3]) for i in live]),
                args.device,
            )
            end[live] = values
        ends: dict[tuple[int, int], dict] = {}
        for (g, m, key, _), v in zip(lines, end):
            ends.setdefault((g, m), {})[key] = float(v)

        # Targets per variant.
        variants = ["B1", "B2", "B3", "B4", "ratio", "mass", "mean2", "mean4", "meanmass", "gap0.1", "gap0.2", "sf"]
        res = {v: {"z": [], "argmax": [], "bias_q": [], "branches": []} for v in variants}
        for g, (rows, e) in enumerate(zip(plan, exps)):
            for v in variants:
                q = (-e.child_values).astype(np.float64)  # 1-ply q, root POV
                for m, mv, replies, prob in rows:
                    br = ends.get((g, m))
                    if br is None:
                        continue
                    if v == "sf":
                        q[m], nb = br["sf"], 1
                    elif v.startswith(("mean", "gap")):
                        pr = np.array(prob)
                        nb = (
                            len(replies)
                            if v in ("mean4", "gap0.1", "gap0.2")
                            else 2
                            if v == "mean2"
                            else ADAPTIVE["mass"](pr)
                        )
                        nb = min(nb, len(replies))
                        vals = np.array([br[b] for b in range(nb)])
                        if v.startswith("mean"):
                            q[m] = float((pr[:nb] * vals).sum() / pr[:nb].sum())
                        else:
                            q[m] = float(vals.min()) if vals.min() < vals[0] - float(v[3:]) else float(vals[0])
                        res[v]["bias_q"].append(q[m] - br["sf"])
                    else:
                        nb = int(v[1]) if v[0] == "B" else ADAPTIVE[v](np.array(prob))
                        nb = min(nb, len(replies))
                        q[m] = min(br[b] for b in range(nb))
                        res[v]["bias_q"].append(q[m] - br["sf"])
                    res[v]["branches"].append(nb)
                res[v]["z"].append(float(q.max()))
                res[v]["argmax"].append(e.moves[int(np.argmax(q))])

        # Stockfish's value of each target's argmax move.
        known = []
        for g, s in enumerate(sf):
            k = {mv: -c["E"] for mv, c in s["children"].items()}
            k[s["best"]] = s["E"]
            known.append(k)
        extra = sorted(
            {
                (g, res[v]["argmax"][g])
                for v in variants
                for g in range(len(fens))
                if res[v]["argmax"][g] not in known[g]
            }
        )
        print(f"{len(extra)} extra argmax searches", flush=True)
        for g, mv, val in pool.imap_unordered(
            _sf_move, [(g, fens[g], mv, args.reply_nodes) for g, mv in extra], chunksize=8
        ):
            known[g][mv] = val

    # Part 1: replies.
    Eroot = np.array([s["E"] for s in sf])
    out: dict = {"roots": len(fens), "replies": {}, "targets": {}}
    rep_rows: dict[str, list] = {}
    for g, rows in enumerate(plan):
        for m, mv, replies, prob in rows:
            c = sf[g]["children"].get(mv)
            if c is None:
                continue
            reg = [c["E"] - c["scores"][r] for r in replies]
            best_rank = replies.index(c["best"]) + 1 if c["best"] in replies else 99
            ad = {k: min(reg[: max(1, min(f(np.array(prob)), len(reg)))]) for k, f in ADAPTIVE.items()}
            nb = {k: max(1, min(f(np.array(prob)), len(reg))) for k, f in ADAPTIVE.items()}
            row = (best_rank, [min(reg[:b]) for b in range(1, BMAX + 1)], c["good"], ad, nb)
            for key in (bucket(c["E"]), "all"):
                rep_rows.setdefault(key, []).append(row)
    for key, rows in rep_rows.items():
        rank = np.array([r[0] for r in rows])
        reg = np.array([r[1] for r in rows])  # (n, BMAX) regret of the best among the prior's top b
        o = {
            "n": len(rows),
            "good_replies_mean": float(np.mean([r[2] for r in rows])),
            "single_good_reply": float(np.mean([r[2] == 1 for r in rows])),
        }
        for b in range(1, BMAX + 1):
            o[f"best_in_top{b}"] = float(np.mean(rank <= b))
            o[f"regret_top{b}"] = float(reg[:, b - 1].mean())
            o[f"bad_top{b}"] = float(np.mean(reg[:, b - 1] > 0.2))
            o[f"good_top{b}"] = float(np.mean(reg[:, b - 1] <= GOOD))
        for k in ADAPTIVE:
            a = np.array([r[3][k] for r in rows])
            o[f"regret_{k}"], o[f"bad_{k}"], o[f"good_{k}"] = (
                float(a.mean()),
                float(np.mean(a > 0.2)),
                float(np.mean(a <= GOOD)),
            )
            o[f"branches_{k}"] = float(np.mean([r[4][k] for r in rows]))
        out["replies"][key] = o

    # Part 2: targets.
    def rankcorr(x: np.ndarray, y: np.ndarray) -> float:
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
        return float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 2 else float("nan")

    buckets = np.array([bucket(e) for e in Eroot])
    zsf = np.array(res["sf"]["z"])
    for v in variants:
        z = np.array(res[v]["z"])
        regret = np.array([max(0.0, Eroot[g] - known[g][res[v]["argmax"][g]]) for g in range(len(fens))])
        for key in ("better", "balanced", "worse", "all"):
            sel = np.ones(len(z), bool) if key == "all" else buckets == key
            if sel.sum() < 3:
                continue
            out["targets"][f"{v} {key}"] = {
                "n": int(sel.sum()),
                "rank_corr_z": rankcorr(z[sel], Eroot[sel]),
                "z_minus_ref": float((z[sel] - zsf[sel]).mean()),
                "argmax_regret": float(regret[sel].mean()),
                "argmax_good": float(np.mean(regret[sel] <= GOOD)),
                "argmax_bad": float(np.mean(regret[sel] > 0.2)),
            }
        out["targets"][f"{v} all"]["branches_mean"] = float(np.mean(res[v]["branches"]))
        if res[v]["bias_q"]:
            out["targets"][f"{v} all"]["q_minus_ref"] = float(np.mean(res[v]["bias_q"]))

    out["raw"] = [
        {
            "fen": fens[g],
            "E": float(Eroot[g]),
            "known": known[g],
            "q1": {mv: float(-cv) for mv, cv in zip(exps[g].moves, exps[g].child_values)},
            "lines": [
                {
                    "move": mv,
                    "replies": rep,
                    "prob": prob,
                    "ends": ends.get((g, m)),
                    "sf_reply": sf[g]["children"].get(mv, {}).get("best"),
                    "reply_scores": sf[g]["children"].get(mv, {}).get("scores"),
                }
                for m, mv, rep, prob in rows
            ],
        }
        for g, rows in enumerate(plan)
    ]
    print(json.dumps({k: v for k, v in out.items() if k != "raw"}, indent=1))
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
