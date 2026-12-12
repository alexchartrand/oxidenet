"""Usage: uv run python scripts/branch_target_check.py <gen.pt>[,<gen.pt>...] <roots per endgame> <out.json>

How good is the lines' D-ply backup target with B = 1, 2, 3 defender branches, against the tablebase?
With B > 1 the branches are combined by the min (`--branch-backup min`, rows "B=2") or the prior-weighted
mean (`--branch-backup mean`, rows "B=2 mean").

For each checkpoint and variant, from the same random roots (both sides to move): the backup q of every root
move (training's `line_backup`, K = 4, D = 4), its value target max_a q_backup and policy target
softmax(q_backup / tau), compared with the exact q*(a) = -gamma * V*(child).
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from oxidenet._core import Tablebase
from oxidenet.game import Game
from oxidenet.models import build_model
from oxidenet.sandbox.actor import expand, terminal_value
from oxidenet.sandbox.positions import exact_value, random_positions
from oxidenet.sandbox.targets import line_backup, policy_targets
from oxidenet.sandbox.thinker import play_lines

GAMMA, TAU, K, D = 0.97, 0.02, 4, 4
torch.set_num_threads(4)
tb = Tablebase("output/tablebases")
rng = random.Random(777)
roots = [(eg, f, d) for eg in ("KRvK", "KQvK", "KRRvK") for f, d in random_positions(tb, eg, int(sys.argv[2]), rng)]
games = [Game(f) for _, f, _ in roots]


def child_exact(game: Game, move: str) -> float:
    c = game.copy()
    c.make_move(move)
    t = terminal_value(c, 2)
    if t is not None:
        return t
    try:
        return exact_value(tb.probe_dtm(c.fen()), GAMMA)
    except ValueError:
        return 0.0


rows = {}
for ckpt_path in sys.argv[1].split(","):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["args"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    exps = expand(model, games, GAMMA, 2)
    qstar = [np.array([-GAMMA * child_exact(g, m) for m in e.moves]) for g, e in zip(games, exps)]
    vstar = np.array([exact_value(d, GAMMA) for *_, d in roots])
    name = ckpt_path.split("/")[-2]
    one_arg = None
    for B, how in ((1, "min"), (2, "min"), (2, "mean"), (3, "min"), (3, "mean")):
        torch.manual_seed(0)
        la = play_lines(model, games, K, D, 2, "cpu", branch=B)
        vt, opt_arg, opt_mass, line_err, line_opt, arg = [], [], [], [], [], []
        for i, (g, e) in enumerate(zip(games, exps)):
            qb = line_backup(e.q, e.slots, la.root_move[i], la.valid[i], la.value[i], GAMMA, la.reply_prob[i], how)
            qs = qstar[i]
            vt.append(qb.max())
            best = np.isclose(qs, qs.max(), atol=1e-6)
            a = int(np.argmax(qb))
            arg.append(a)
            opt_arg.append(best[a])
            opt_mass.append(policy_targets(qb, TAU)[best].sum())
            has_line = np.isin(e.slots[: len(qs)], la.root_move[i][la.root_move[i] >= 0])
            line_err.append(qb[has_line] - qs[has_line])
        vt = np.array(vt)
        for side, mask in (("win", vstar > 0), ("loss", vstar < 0)):
            err = vt[mask] - vstar[mask]
            le = np.concatenate([line_err[i] for i in np.nonzero(mask)[0]])
            r = {
                "value_bias": float(err.mean()),
                "value_mae": float(np.abs(err).mean()),
                "value_corr": float(np.corrcoef(vt[mask], vstar[mask])[0, 1]),
                "line_q_bias": float(le.mean()),
                "line_q_mae": float(np.abs(le).mean()),
                "line_q_optimistic": float((le > 0.02).mean()),
                "policy_argmax_optimal": float(np.mean([opt_arg[i] for i in np.nonzero(mask)[0]])),
                "policy_mass_optimal": float(np.mean([opt_mass[i] for i in np.nonzero(mask)[0]])),
            }
            if one_arg is not None:
                r["argmax_changed_vs_B1"] = float(np.mean([arg[i] != one_arg[i] for i in np.nonzero(mask)[0]]))
            label = f"{name} B={B}{' mean' if how == 'mean' else ''} {side}"
            rows[label] = r
            print(label, json.dumps({k: round(v, 3) for k, v in r.items()}), flush=True)
        if B == 1:
            one_arg = arg
Path(sys.argv[3]).write_text(json.dumps(rows, indent=1))
