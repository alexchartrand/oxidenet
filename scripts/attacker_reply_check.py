"""Usage: uv run python scripts/attacker_reply_check.py <gen.pt>[,<gen.pt>...]

Mirror of sandbox.defense for the other half: from defender-to-move roots, after each of the prior's
top-4 defender moves, is the prior's top attacker reply DTM-optimal (fastest mate)?"""

import random
import sys

import numpy as np
import torch

from oxidenet._core import Tablebase
from oxidenet.game import Game
from oxidenet.models import build_model
from oxidenet.sandbox.actor import legal_slots, run_net, terminal_value
from oxidenet.sandbox.positions import random_positions

tb = Tablebase("output/tablebases")
for path in sys.argv[1].split(","):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["args"])
    m.load_state_dict(ck["model"])
    m.eval()
    rng = random.Random(12345)
    roots = [
        Game(f)
        for eg in ("KRvK", "KQvK", "KRRvK")
        for f, _ in random_positions(tb, eg, 200, rng, attacker_to_move=False)
    ]
    lg, _ = run_net(m, np.stack([g.encode() for g in roots]), np.stack([legal_slots(g) for g in roots]))
    nodes = []
    for g, row in zip(roots, lg):
        mv = g.legal_moves()
        for i in np.argsort(-row[: len(mv)], kind="stable")[:4]:
            c = g.copy()
            c.make_move(mv[i])
            if terminal_value(c, 2) is None:
                nodes.append(c)
    lg, _ = run_net(m, np.stack([g.encode() for g in nodes]), np.stack([legal_slots(g) for g in nodes]))
    ranks, lost = [], []
    for node, row in zip(nodes, lg):
        mv = node.legal_moves()
        d = []
        for x in mv:
            c = node.copy()
            c.make_move(x)
            t = terminal_value(c, 2)
            if t is not None:
                d.append(0 if t == -1 else 10_000)  # mate now; a draw is the worst for the attacker
                continue
            try:
                k = tb.probe_dtm(c.fen())
            except ValueError:
                k = None
            d.append(10_000 if k is None or k > 0 else -k)  # plies until the defender is mated
        d = np.array(d)
        order = np.argsort(-row[: len(mv)], kind="stable")
        ranks.append(int(np.nonzero(d[order] == d.min())[0][0]) + 1)
        lost.append(min(int(d[order[0]] - d.min()), 50))
    r = np.array(ranks)
    print(
        path.split("/")[-2],
        len(r),
        " ".join(f"top{k} {np.mean(r <= k):.0%}" for k in (1, 2, 3, 4)),
        f"plies lost by top1 {np.mean(lost):.1f}",
    )
