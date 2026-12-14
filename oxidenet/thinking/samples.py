"""Training positions: how they are recorded, the samples made from them and the replay buffer of the last
generations, in memory."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import torch

from oxidenet.game import NUM_PLANES

from .expand import MAX_MOVES
from .targets import lambda_returns, line_backup, nstep_returns, policy_targets


@dataclass
class Position:
    """A position where a move was chosen during self-play."""

    planes: np.ndarray
    """(NUM_PLANES, 8, 8) uint8."""
    slots: np.ndarray
    """(MAX_MOVES,) int16 policy indices of the legal moves, -1 padding."""
    q: np.ndarray
    """(n_moves,) 1-ply value of each legal move, aligned with the slots."""
    value: float
    """The network's V(s) for the side to move when the move was chosen."""
    move: int
    """Index of the move played in the slots."""
    behavior_prob: float = 1.0
    """Probability the acting distribution gave the move played (1 at temperature 0)."""
    lines: object = None
    """ThinkNet: the root's lines (a `lines.LineArrays` for this position alone), else None."""
    budget_policy: np.ndarray | None = None
    """ThinkNet: the final policy (n_moves,) of the thinker with the bigger budget, if requested."""
    prior_logits: np.ndarray | None = None
    """The prior's logits (n_moves,), if the backup's policy target keeps the prior (`targets.policy_targets`)."""


@dataclass
class Trajectory:
    """One self-play game, from the positions' point of view."""

    start_fen: str
    endgame: str
    positions: list[Position] = field(default_factory=list)
    end_value: float = 0.0
    """Value of the final position for its side to move: exact (-1 mated, 0 draw) if `terminal`, else
    the network's V (a truncated game: max plies or the 50-move rule)."""
    terminal: bool = False
    result: str = ""
    """"mate", "draw" or "truncated"."""


FIELDS = (
    "planes",
    "slots",
    "policy",
    "value",
    "move",
    "advantage",
    "behavior_prob",
    "line_planes",
    "line_move",
    "line_valid",
    "line_result",
    "line_value",
    "budget_policy",
    "child_value",
    "child_result",
    "backup_policy",
    "backup_value",
    "backup_q",
    "result",
    "source",
)


@dataclass
class Samples:
    """Training samples: planes (N, NUM_PLANES, 8, 8) uint8, slots (N, MAX_MOVES) int16 policy indices
    (-1 padding), policy (N, MAX_MOVES) float32 targets aligned with the slots, value (N,) float32 target.
    For the policy gradient: move (N,) int16 slot of the move played, advantage (N,) float32
    q(move) - V(s), behavior_prob (N,) float32 probability the actor gave the move played.
    For ThinkNet's reader (K = D = 0 otherwise): the root's lines, line_planes (N, K, D, NUM_PLANES, 8, 1)
    uint8 (the binary planes bit-packed along the files), line_move (N, K) int16 policy index of each
    line's root move (-1: no line), line_valid (N, K, D) bool, line_result (N, K, D) int8 (see
    `lines.LineArrays`), line_value (N, K, D) float16, and budget_policy (N, MAX_MOVES) float32, the bigger thinker's final policy
    aligned with the slots (zeros if not recorded). Full width at ply 1 (width W = MAX_MOVES, else 0):
    child_value (N, W) float16 and child_result (N, W) int8, aligned with the slots. The lines' D-ply
    backup (`targets.line_backup`; the 1-ply values without lines): backup_policy (N, MAX_MOVES)
    float32, softmax(q_backup / tau) (times the prior if `make_samples` is given it), backup_value (N,) float32, max q_backup,
    and backup_q (N, MAX_MOVES) float32, q_backup itself (0 on the padding). Full-chess roots
    (`training.thinknet`; zeros in self-play): result (N,) float32, the game's result for the side to
    move (1 / 0 / -1), and source (N,) int8, where the root comes from (`training.thinknet.OTB` / `PUZZLE`)."""

    planes: np.ndarray
    slots: np.ndarray
    policy: np.ndarray
    value: np.ndarray
    move: np.ndarray
    advantage: np.ndarray
    behavior_prob: np.ndarray
    line_planes: np.ndarray
    line_move: np.ndarray
    line_valid: np.ndarray
    line_result: np.ndarray
    line_value: np.ndarray
    budget_policy: np.ndarray
    child_value: np.ndarray
    child_result: np.ndarray
    backup_policy: np.ndarray
    backup_value: np.ndarray
    backup_q: np.ndarray
    result: np.ndarray
    source: np.ndarray

    def __len__(self) -> int:
        return len(self.value)

    @staticmethod
    def concat(parts: list[Samples]) -> Samples:
        if not parts:
            return Samples(
                np.empty((0, NUM_PLANES, 8, 8), np.uint8),
                np.empty((0, MAX_MOVES), np.int16),
                np.empty((0, MAX_MOVES), np.float32),
                np.empty(0, np.float32),
                np.empty(0, np.int16),
                np.empty(0, np.float32),
                np.empty(0, np.float32),
                np.empty((0, 0, 0, NUM_PLANES, 8, 1), np.uint8),
                np.empty((0, 0), np.int16),
                np.empty((0, 0, 0), bool),
                np.empty((0, 0, 0), np.int8),
                np.empty((0, 0, 0), np.float16),
                np.empty((0, MAX_MOVES), np.float32),
                np.empty((0, 0), np.float16),
                np.empty((0, 0), np.int8),
                np.empty((0, MAX_MOVES), np.float32),
                np.empty(0, np.float32),
                np.empty((0, MAX_MOVES), np.float32),
                np.empty(0, np.float32),
                np.empty(0, np.int8),
            )
        return Samples(*(np.concatenate([getattr(p, f) for p in parts]) for f in FIELDS))


def make_samples(
    trajs: list[Trajectory],
    *,
    gamma: float,
    value_target: str = "td",
    lam: float = 0.0,
    nstep: int = 4,
    tau: float = 0.02,
    branch_backup: str = "min",
) -> Samples:
    """One sample per position played. Value target:
    - "td": TD(lambda) along the game (`lam` 0: 1-step, 1: the discounted result),
    - "nstep": n-step TD along the game,
    - "max": the 1-ply backup max_a q(a) over every legal move,
    - "backup": max_a of the lines' D-ply backup (the 1-ply q for moves without lines; "max" without lines),
      the opponent's branches combined by `branch_backup` ("min" or the prior-weighted "mean"),
    - "backup-mean": the mean of the same backup under its policy target (`backup_policy`), without the
      upward bias of a max over noisy values.
    Policy target: softmax(q / tau) over every legal move; the backup's is proportional to
    prior * exp(q_backup / tau) at the positions with `prior_logits`. Policy-gradient advantage: the one-step
    q(move) - V(s), i.e. -gamma * V(s') (exact at a game end) minus the actor's V(s)."""
    parts = []
    for traj in trajs:
        if not traj.positions:
            continue
        T = len(traj.positions)
        backup_q = [
            line_backup(
                p.q, p.slots, p.lines.root_move, p.lines.valid, p.lines.value, gamma, p.lines.reply_prob, branch_backup
            )
            if p.lines is not None
            else p.q
            for p in traj.positions
        ]
        backup_p = [policy_targets(q, tau, p.prior_logits) for q, p in zip(backup_q, traj.positions)]
        values = np.array([p.value for p in traj.positions], dtype=np.float32)
        if value_target == "backup":
            v = np.array([q.max() for q in backup_q], dtype=np.float32)
        elif value_target == "backup-mean":
            v = np.array([(p * q).sum() for p, q in zip(backup_p, backup_q)], dtype=np.float32).clip(-1, 1)
        elif value_target == "td":
            v = lambda_returns(values, traj.end_value, gamma, lam)
        elif value_target == "nstep":
            v = nstep_returns(values, traj.end_value, gamma, nstep)
        elif value_target == "max":
            v = np.array([p.q.max() for p in traj.positions], dtype=np.float32)
        else:
            raise ValueError(f"unknown value target {value_target!r}")
        policy = np.zeros((T, MAX_MOVES), np.float32)
        budget = np.zeros((T, MAX_MOVES), np.float32)
        backup = np.zeros((T, MAX_MOVES), np.float32)
        q_table = np.zeros((T, MAX_MOVES), np.float32)
        for row, p in enumerate(traj.positions):
            policy[row, : len(p.q)] = policy_targets(p.q, tau)
            backup[row, : len(p.q)] = backup_p[row]
            q_table[row, : len(p.q)] = backup_q[row]
            if p.budget_policy is not None:
                budget[row, : len(p.budget_policy)] = p.budget_policy
        if traj.positions[0].lines is not None:
            lines = [p.lines for p in traj.positions]
            line_planes = np.packbits(np.stack([ln.planes for ln in lines]), axis=-1)
            line_move = np.stack([ln.root_move for ln in lines]).astype(np.int16)
            line_valid = np.stack([ln.valid for ln in lines])
            line_result = np.stack([ln.result for ln in lines])
            line_value = np.stack([ln.value for ln in lines]).astype(np.float16)
        else:
            line_planes = np.zeros((T, 0, 0, NUM_PLANES, 8, 1), np.uint8)
            line_move = np.zeros((T, 0), np.int16)
            line_valid = np.zeros((T, 0, 0), bool)
            line_result = np.zeros((T, 0, 0), np.int8)
            line_value = np.zeros((T, 0, 0), np.float16)
        if traj.positions[0].lines is not None and traj.positions[0].lines.child_slot is not None:
            child_value = np.stack([p.lines.child_value for p in traj.positions]).astype(np.float16)
            child_result = np.stack([p.lines.child_result for p in traj.positions]).astype(np.int8)
        else:
            child_value, child_result = np.zeros((T, 0), np.float16), np.zeros((T, 0), np.int8)
        parts.append(
            Samples(
                planes=np.stack([p.planes for p in traj.positions]),
                slots=np.stack([p.slots for p in traj.positions]),
                policy=policy,
                value=v,
                move=np.array([p.move for p in traj.positions], dtype=np.int16),
                advantage=np.array([p.q[p.move] - p.value for p in traj.positions], dtype=np.float32),
                behavior_prob=np.array([p.behavior_prob for p in traj.positions], dtype=np.float32),
                line_planes=line_planes,
                line_move=line_move,
                line_valid=line_valid,
                line_result=line_result,
                line_value=line_value,
                budget_policy=budget,
                child_value=child_value,
                child_result=child_result,
                backup_policy=backup,
                backup_value=np.array([q.max() for q in backup_q], dtype=np.float32),
                backup_q=q_table,
                result=np.zeros(T, np.float32),
                source=np.zeros(T, np.int8),
            )
        )
    return Samples.concat(parts)


class ReplayBuffer:
    """The samples of the last `generations` generations; sampled uniformly."""

    def __init__(self, generations: int) -> None:
        self.generations = generations
        self._parts: OrderedDict[int, Samples] = OrderedDict()
        self._all: Samples | None = None

    def add(self, generation: int, samples: Samples) -> None:
        self._parts[generation] = samples
        while len(self._parts) > self.generations:
            self._parts.popitem(last=False)
        self._all = None

    def __len__(self) -> int:
        return sum(len(p) for p in self._parts.values())

    def all(self) -> Samples:
        if self._all is None:
            self._all = Samples.concat(list(self._parts.values()))
        return self._all

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        data = self.all()
        return to_batch(data, rng.integers(0, len(data), batch_size))


def to_batch(data: Samples, i: np.ndarray) -> dict[str, torch.Tensor]:
    """The samples at indices `i` as a training batch (line planes unpacked, indices as int64)."""
    return {
        "planes": torch.from_numpy(data.planes[i]),
        "slots": torch.from_numpy(data.slots[i].astype(np.int64)),
        "policy": torch.from_numpy(data.policy[i]),
        "value": torch.from_numpy(data.value[i]),
        "move": torch.from_numpy(data.move[i].astype(np.int64)),
        "advantage": torch.from_numpy(data.advantage[i]),
        "behavior_prob": torch.from_numpy(data.behavior_prob[i]),
        "line_planes": torch.from_numpy(np.unpackbits(data.line_planes[i], axis=-1)),
        "line_move": torch.from_numpy(data.line_move[i].astype(np.int64)),
        "line_valid": torch.from_numpy(data.line_valid[i]),
        "line_result": torch.from_numpy(data.line_result[i].astype(np.int64)),
        "line_value": torch.from_numpy(data.line_value[i].astype(np.float32)),
        "budget_policy": torch.from_numpy(data.budget_policy[i]),
        "child_value": torch.from_numpy(data.child_value[i].astype(np.float32)),
        "child_result": torch.from_numpy(data.child_result[i].astype(np.int64)),
        "backup_policy": torch.from_numpy(data.backup_policy[i]),
        "backup_value": torch.from_numpy(data.backup_value[i]),
        "backup_q": torch.from_numpy(data.backup_q[i]),
        "result": torch.from_numpy(data.result[i]),
        "source": torch.from_numpy(data.source[i].astype(np.int64)),
    }
