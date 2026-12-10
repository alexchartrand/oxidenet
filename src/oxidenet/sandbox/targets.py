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


def policy_targets(q: np.ndarray, tau: float) -> np.ndarray:
    """The 1-ply policy-improvement target softmax(q / tau) over a position's legal moves."""
    z = q / tau
    z = np.exp(z - z.max())
    return (z / z.sum()).astype(np.float32)


def line_backup(
    q: np.ndarray, slots: np.ndarray, root_move: np.ndarray, valid: np.ndarray, value: np.ndarray, gamma: float
) -> np.ndarray:
    """The D-ply backup of a root's moves from its lines: for a move with lines, the minimum over its
    lines (the defender's branches) of gamma^(j + 1) times the value at the line's last ply j, from the
    root side's point of view (exact if the line ended there); for a move without lines, its 1-ply q.

    q (n_moves,) the 1-ply values, slots (>= n_moves,) the moves' policy indices; root_move (L,),
    valid (L, D) and value (L, D) as in `thinker.LineArrays` (value for the side to move at each ply)."""
    out = q.astype(np.float32).copy()
    found: dict[int, float] = {}
    for line in range(len(root_move)):
        plies = np.nonzero(valid[line])[0]
        if root_move[line] < 0 or not len(plies):
            continue
        j = int(plies[-1])
        v = float(value[line, j])
        backed = gamma ** (j + 1) * (-v if j % 2 == 0 else v)
        move = int(root_move[line])
        found[move] = min(found.get(move, backed), backed)
    if found:
        index = {int(s): i for i, s in enumerate(slots[: len(q)])}
        for move, backed in found.items():
            out[index[move]] = backed
    return out
