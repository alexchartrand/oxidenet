"""Value and policy targets from self-play games.

Values are for the side to move and the board flips every ply, so a bootstrapped target is negated
and discounted once per ply: target(s_t) = -gamma * V(s_{t+1}).
"""

from __future__ import annotations

import numpy as np


def lambda_returns(values: np.ndarray, end_value: float, gamma: float, lam: float) -> np.ndarray:
    """TD(lambda) targets for the positions s_0..s_{T-1} of a game, from the network's values V(s_t)
    and the value of the final position s_T (exact if the game ended by the rules):

        G_t = -gamma * ((1 - lam) * V(s_{t+1}) + lam * G_{t+1}),   G_T = V(s_T)

    lam = 0 is 1-step TD (-gamma * V(s_{t+1})), lam = 1 the discounted game result."""
    out = np.empty(len(values), dtype=np.float32)
    next_v = next_g = end_value
    for t in range(len(values) - 1, -1, -1):
        out[t] = -gamma * ((1 - lam) * next_v + lam * next_g)
        next_v, next_g = values[t], out[t]
    return out


def nstep_returns(values: np.ndarray, end_value: float, gamma: float, n: int) -> np.ndarray:
    """n-step TD targets: G_t = (-gamma)^k * V(s_{t+k}) with k = min(n, T - t), V(s_T) = end_value."""
    v = np.append(np.asarray(values, dtype=np.float64), end_value)
    T = len(values)
    t = np.arange(T)
    k = np.minimum(n, T - t)
    return ((-gamma) ** k * v[t + k]).astype(np.float32)


def policy_targets(q: np.ndarray, tau: float, prior_logits: np.ndarray | None = None) -> np.ndarray:
    """The policy-improvement target over a position's legal moves: softmax(q / tau), or with the prior's
    logits for the same moves, proportional to prior * exp(q / tau) (where the values say nothing, the
    target is the prior)."""
    z = q / tau if prior_logits is None else prior_logits + q / tau
    z = np.exp(z - z.max())
    return (z / z.sum()).astype(np.float32)


def line_backup(
    q: np.ndarray,
    slots: np.ndarray,
    root_move: np.ndarray,
    valid: np.ndarray,
    value: np.ndarray,
    gamma: float,
    reply_prob: np.ndarray | None = None,
    how: str = "min",
) -> np.ndarray:
    """The D-ply backup of a root's moves from its lines: for a move with lines, gamma^(j + 1) times the
    value at each line's last ply j, from the root side's point of view (exact if the line ended there),
    combined over the move's lines (the opponent's branches) by `how`: "min" (the root side assumes the
    worst reply), or "mean", weighted by the prior's probability of each branch's reply (`reply_prob`;
    equal weights if None). A move without lines keeps its 1-ply q.

    q (n_moves,) the 1-ply values, slots (>= n_moves,) the moves' policy indices; root_move (L,),
    valid (L, D), value (L, D) and reply_prob (L,) as in `thinker.LineArrays` (value for the side to
    move at each ply)."""
    if how not in ("min", "mean"):
        raise ValueError(f"unknown branch backup {how!r}")
    out = q.astype(np.float32).copy()
    found: dict[int, list[tuple[float, float]]] = {}
    for line in range(len(root_move)):
        plies = np.nonzero(valid[line])[0]
        if root_move[line] < 0 or not len(plies):
            continue
        j = int(plies[-1])
        v = float(value[line, j])
        backed = gamma ** (j + 1) * (-v if j % 2 == 0 else v)
        weight = 1.0 if reply_prob is None else float(reply_prob[line])
        found.setdefault(int(root_move[line]), []).append((backed, weight))
    if found:
        index = {int(s): i for i, s in enumerate(slots[: len(q)])}
        for move, ends in found.items():
            backed = np.array([b for b, _ in ends])
            if how == "min":
                out[index[move]] = backed.min()
            else:
                w = np.array([w for _, w in ends])
                out[index[move]] = (w * backed).sum() / w.sum() if w.sum() > 0 else backed.mean()
    return out
