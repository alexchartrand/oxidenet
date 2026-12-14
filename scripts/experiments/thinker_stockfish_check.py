"""Does thinking help on ordinary positions? The moves and values of LoopNets and ThinkNets against Stockfish
(docs/backlog.md, ThinkNet step 3, phase 2b).

    uv run --with chess python scripts/experiments/thinker_stockfish_check.py runs/best.pt \\
        runs/phase2a/pilot-policypuzzles/gen-010.pt --roots runs/chess-branch/result2.json --stockfish <stockfish> \\
        --workers 8 --device cuda --cache sf_moves.json --puzzles data/puzzles.csv --out thinker_check.json

The roots and Stockfish's expected score E = W - L of each come from `chess_branch_check.py --out` ("raw"):
random positions of OxideNET's games. The first checkpoint is the baseline (the LoopNet the others started from).
Rows per network, all with `Engine`'s rules (a mate in one is always played, no moves-left head):

- "prior": the policy and value without thinking (a LoopNet has only this row and "target");
- "D=d": the thinker, K = --lines lines of d plies, B = --branch, every child (wide) seen by the reader;
- "B=1": the thinker at --depth without branching; "no memory": at --depth, its lines and children dropped;
- "target": the training target (`training.thinknet.root_samples` with phase 2b's settings): its argmax, without
  the engine's rules, and z. A diagnostic only: at play time the reader picks the move.

Scores:

- regret: the expected score the move gives away. Every move any network picks is searched by Stockfish with the
  same --nodes (kept in --cache, so a later run with one more checkpoint only searches the new moves); the
  reference is the best of E and those searches, the same for every row of a root, so differences between rows
  don't depend on it. "Bad" = more than 0.2 lost, "good" = at most 0.05.
- values against E: rank correlation, mean absolute error, mean V - E. The networks' scale (human results) is not
  Stockfish's, so compare these with the baseline's, not with 0.

Differences are paired over roots, with a 95% bootstrap interval, over all roots and over the balanced ones
(|E| < 0.3: in a decided position nearly every move keeps E, and most of the saved roots are decided). They cover the choice of positions, not the
training seed. With --puzzles, the same rows (but the target) also solve the puzzles.

torch and oxidenet are imported inside the functions: the Stockfish workers import this module too.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

GOOD, BAD = 0.05, 0.2
BUCKETS = ("all", "better", "balanced", "worse")


def engines(model, args: argparse.Namespace) -> dict:
    """{row name: Engine} for a network."""
    from oxidenet.engine import Engine, ThinkOptions
    from oxidenet.models import ThinkNet

    options = {"prior": ThinkOptions(memory="prior")}
    if isinstance(model, ThinkNet):
        for d in args.depths:
            options[f"D={d}"] = ThinkOptions(args.lines, d, args.branch, True)
        if args.branch > 1:
            options["B=1"] = ThinkOptions(args.lines, args.depth, 1, True)
        options["no memory"] = ThinkOptions(args.lines, args.depth, args.branch, True, "none")
    return {k: Engine(model, args.device, moves_left_margin=0, think_options=o) for k, o in options.items()}


def pick(engine, games: list) -> tuple[list[str], list[float]]:
    """`Engine.choose`'s moves, with the network's value of every position (a mate in one included)."""
    moves, values = [], []
    for game, (logits, value, left) in zip(games, engine.evaluate(games)):
        legal = game.legal_moves()
        mate, stalemates, repeats = engine.check_moves(legal, game)
        moves.append(mate or engine._pick(legal, stalemates, repeats, logits, value, left)[0])
        values.append(float(value))
    return moves, values


def target(model, games: list, args: argparse.Namespace) -> tuple[list[str], list[float]]:
    """The training target's argmax move and its z."""
    from oxidenet.engine import LINE_REPETITION
    from oxidenet.training.thinknet import OTB, Root, root_samples

    samples = root_samples(
        model,
        [Root(g, g.legal_moves()[0], 0.0, OTB) for g in games],
        lines=args.lines,
        depth=args.depth,
        branch=args.branch,
        wide=False,
        gamma=1.0,
        tau=args.tau,
        branch_backup=args.branch_backup,
        repetition=LINE_REPETITION,
        device=args.device,
        target_prior=True,
        value_target="mean",
    )
    moves = [g.legal_moves()[int(p[: len(g.legal_moves())].argmax())] for g, p in zip(games, samples.backup_policy)]
    return moves, samples.value.tolist()


def network_rows(model, fens: list[str], args: argparse.Namespace) -> dict[str, dict]:
    """{row: {"moves", "values"}} of a network on the roots."""
    from oxidenet.game import Game

    rows = {}
    players = {k: lambda games, e=e: pick(e, games) for k, e in engines(model, args).items()}
    players["target"] = lambda games: target(model, games, args)
    for name, play in players.items():
        start = time.monotonic()
        moves, values = [], []
        for s in range(0, len(fens), args.batch):
            m, v = play([Game(f) for f in fens[s : s + args.batch]])
            moves += m
            values += v
        rows[name] = {"moves": moves, "values": values}
        print(f"  {name}: {time.monotonic() - start:.0f}s", flush=True)
    return rows


def solve_puzzles(model, args: argparse.Namespace) -> dict[str, list[int]]:
    """{row: 1 per solved puzzle} of a network."""
    from oxidenet.evaluation.puzzles import read_puzzles, solve_all

    puzzles = [(p.fen, p.moves) for p in read_puzzles(args.puzzles, args.puzzle_limit)]
    out = {}
    for name, engine in engines(model, args).items():
        start = time.monotonic()
        solved: list[bool] = []
        for s in range(0, len(puzzles), args.batch):
            solved += solve_all(engine, puzzles[s : s + args.batch])
        out[name] = [int(x) for x in solved]
        print(f"  {name}: {100 * np.mean(solved):.1f}% ({time.monotonic() - start:.0f}s)", flush=True)
    return out


def search_moves(wanted: set[tuple[str, str]], args: argparse.Namespace) -> dict[tuple[str, str], float]:
    """Stockfish's expected score of every (fen, move), for the side that plays it."""
    from chess_branch_check import _init, _sf_move

    cache: dict[str, float] = {}
    if args.cache is not None and args.cache.exists():
        saved = json.loads(args.cache.read_text())
        if saved["nodes"] != args.nodes:
            raise SystemExit(f"{args.cache} has searches of {saved['nodes']} nodes, not {args.nodes}")
        cache = saved["moves"]
    todo = sorted(w for w in wanted if "|".join(w) not in cache)
    print(f"stockfish: {len(todo)} moves to search, {len(wanted) - len(todo)} in the cache", flush=True)
    if todo:
        jobs = [(i, fen, move, args.nodes) for i, (fen, move) in enumerate(todo)]
        with mp.get_context("spawn").Pool(args.workers, _init, (str(args.stockfish),)) as pool:
            for n, (i, move, e) in enumerate(pool.imap_unordered(_sf_move, jobs, chunksize=4), 1):
                cache["|".join((todo[i][0], move))] = e
                if n % 500 == 0:
                    print(f"stockfish {n}/{len(todo)}", flush=True)
        if args.cache is not None:
            args.cache.write_text(json.dumps({"nodes": args.nodes, "moves": cache}))
    return {w: cache["|".join(w)] for w in wanted}


def regrets(
    rows: dict[str, dict], fens: list[str], sf: np.ndarray, known: dict[tuple[str, str], float]
) -> dict[str, np.ndarray]:
    """{row: regret per root}: the reference is the best of Stockfish's root value and the moves searched."""
    scores = {k: np.array([known[fm] for fm in zip(fens, r["moves"])]) for k, r in rows.items()}
    ref = np.maximum(sf, np.max(list(scores.values()), axis=0))
    return {k: ref - s for k, s in scores.items()}


def interval(diff: np.ndarray, resamples: int = 2000) -> tuple[float, float, float]:
    """(mean, 95% bootstrap interval) of paired differences."""
    rng = np.random.default_rng(0)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(resamples)]
    return float(diff.mean()), *(float(x) for x in np.percentile(means, [2.5, 97.5]))


def rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman's correlation, ties sharing their mean rank (Stockfish's E is often exactly 1 or -1)."""

    def ranks(a: np.ndarray) -> np.ndarray:
        _, inverse, counts = np.unique(a, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts - 1) / 2)[inverse]

    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def comparisons(names: list[str], baseline: str, args: argparse.Namespace) -> list[tuple[str, str]]:
    """The pairs (row, reference row) that phase 2b's criteria compare; rows are "<network>:<row>"."""
    pairs = []
    for net in dict.fromkeys(n.rsplit(":", 1)[0] for n in names):
        main = f"{net}:D={args.depth}"
        others = [f"{net}:{r}" for r in ("prior", "no memory", "B=1", *(f"D={d}" for d in args.depths))]
        pairs += [(main, o) for o in (*others, f"{baseline}:prior") if o != main]
        pairs.append((f"{net}:prior", f"{baseline}:prior"))
    return [(a, b) for a, b in dict.fromkeys(pairs) if a != b and a in names and b in names]


def report(
    rows: dict[str, dict], regret: dict[str, np.ndarray], sf: np.ndarray, pairs: list[tuple[str, str]]
) -> dict[str, dict]:
    """Prints the tables; returns their numbers."""
    where = {
        "all": np.ones(len(sf), bool),
        "better": sf >= 0.3,
        "balanced": np.abs(sf) < 0.3,
        "worse": sf <= -0.3,
    }
    out: dict[str, dict] = {"rows": {}, "differences": {}}
    print("\nBy Stockfish's E for the side to move: " + ", ".join(f"{k} {int(where[k].sum())}" for k in BUCKETS))
    print("\n| | Regret | Good / bad | Regret better / balanced / worse | Rank corr V | abs(V - E) | V - E |")
    print("|---|---|---|---|---|---|---|")
    for name, row in rows.items():
        v, r = np.array(row["values"]), regret[name]
        s = {
            "good": float(np.mean(r <= GOOD)),
            "bad": float(np.mean(r > BAD)),
            "rank_corr": rank_corr(v, sf),
            "abs_error": float(np.abs(v - sf).mean()),
            "v_minus_e": {k: float((v - sf)[m].mean()) if m.any() else None for k, m in where.items()},
            "regret": {k: float(r[m].mean()) if m.any() else None for k, m in where.items()},
        }
        out["rows"][name] = s
        parts = " / ".join("-" if s["regret"][k] is None else f"{s['regret'][k]:.3f}" for k in BUCKETS[1:])
        print(
            f"| {name} | {s['regret']['all']:.4f} | {100 * s['good']:.1f}% / {100 * s['bad']:.1f}% | {parts} | "
            f"{s['rank_corr']:.3f} | {s['abs_error']:.3f} | {s['v_minus_e']['all']:+.3f} |"
        )
    print(
        "\n| Difference (negative: the first is better) | Positions | Regret | Bad moves, points |\n|---|---|---|---|"
    )
    for a, b in pairs:
        dr = regret[a] - regret[b]
        db = 100.0 * ((regret[a] > BAD).astype(float) - (regret[b] > BAD))
        out["differences"][f"{a} - {b}"] = d = {}
        for k in ("all", "balanced"):
            if not where[k].any():
                continue
            r, bad = interval(dr[where[k]]), interval(db[where[k]])
            d[k] = {"regret": r, "bad": bad}
            print(
                f"| {a} - {b} | {k} | {r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}] | "
                f"{bad[0]:+.1f} [{bad[1]:+.1f}, {bad[2]:+.1f}] |",
                flush=True,
            )
    return out


def report_puzzles(solved: dict[str, list[int]], pairs: list[tuple[str, str]]) -> dict[str, dict]:
    out: dict[str, dict] = {"rows": {k: float(np.mean(s)) for k, s in solved.items()}, "differences": {}}
    print("\n| | Puzzles solved |\n|---|---|")
    for name, accuracy in out["rows"].items():
        print(f"| {name} | {100 * accuracy:.1f}% |")
    print("\n| Difference (positive: the first is better) | Points |\n|---|---|")
    for a, b in pairs:
        d = interval(100.0 * (np.array(solved[a]) - np.array(solved[b])))
        out["differences"][f"{a} - {b}"] = d
        print(f"| {a} - {b} | {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}] |")
    return out


def network_names(paths: list[Path]) -> list[str]:
    """ "<run directory>/<file>" for each checkpoint, through links (runs/best.pt)."""
    names = [f"{(q := p.resolve()).parent.name}/{q.stem}" for p in paths]
    if len(set(names)) < len(names):
        raise SystemExit(f"two checkpoints have the same name: {names}")
    return names


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="+", help="the baseline first")
    p.add_argument("--roots", type=Path, required=True, help="JSON of chess_branch_check.py --out")
    p.add_argument("--stockfish", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None, help="only the first N roots")
    p.add_argument("--nodes", type=int, default=200_000, help="Stockfish nodes per move searched")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cache", type=Path, default=None, help="JSON of the moves searched, read and updated")
    p.add_argument("--puzzles", type=Path, default=None, help="also solve these puzzles")
    p.add_argument("--puzzle-limit", type=int, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lines", type=int, default=4)
    p.add_argument("--depth", type=int, default=4, help="the trained D: the other rows are compared with it")
    p.add_argument("--depths", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2, 4, 8])
    p.add_argument("--branch", type=int, default=2)
    p.add_argument("--branch-backup", choices=["min", "mean"], default="mean", help='of the "target" row')
    p.add_argument("--tau", type=float, default=0.2, help='of the "target" row')
    p.add_argument("--out", type=Path, default=None, help="JSON: the tables, and every move and value")
    args = p.parse_args(argv)
    if args.depth not in args.depths:
        p.error("--depth must be one of --depths")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    from oxidenet.checkpoint import load_model

    raw = json.loads(args.roots.read_text())["raw"][: args.limit]
    fens = [r["fen"] for r in raw]
    sf = np.array([r["E"] for r in raw])
    print(f"{len(fens)} roots", flush=True)
    names = network_names(args.checkpoints)
    for path in (args.out, args.cache):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    rows: dict[str, dict] = {}
    for name, path in zip(names, args.checkpoints):
        print(name, flush=True)
        model = load_model(path, args.device)
        rows |= {f"{name}:{k}": r for k, r in network_rows(model, fens, args).items()}
        del model
    known = search_moves({fm for r in rows.values() for fm in zip(fens, r["moves"])}, args)
    regret = regrets(rows, fens, sf, known)
    pairs = comparisons(list(rows), names[0], args)
    out = {"args": {k: str(v) for k, v in vars(args).items()}, "positions": report(rows, regret, sf, pairs)}
    out["raw"] = {
        "fens": fens,
        "E": sf.tolist(),
        "rows": {k: {**r, "regret": regret[k].tolist()} for k, r in rows.items()},
    }
    if args.out is not None:
        args.out.write_text(json.dumps(out))

    if args.puzzles is not None:
        solved: dict[str, list[int]] = {}
        for name, path in zip(names, args.checkpoints):
            print(f"{name}, puzzles", flush=True)
            model = load_model(path, args.device)
            solved |= {f"{name}:{k}": s for k, s in solve_puzzles(model, args).items()}
            del model
        out["puzzles"] = report_puzzles(solved, comparisons(list(solved), names[0], args))
        out["raw"]["solved"] = solved
        if args.out is not None:
            args.out.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
