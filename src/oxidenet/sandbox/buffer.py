"""Replay buffer of self-play positions from the last generations, in memory."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch

from oxidenet.game import NUM_PLANES

from .actor import MAX_MOVES, Trajectory
from .targets import lambda_returns, nstep_returns, policy_targets


FIELDS = ("planes", "slots", "policy", "value", "move", "advantage", "behavior_prob")


@dataclass
class Samples:
    """Training samples: planes (N, NUM_PLANES, 8, 8) uint8, slots (N, MAX_MOVES) int16 policy indices
    (-1 padding), policy (N, MAX_MOVES) float32 targets aligned with the slots, value (N,) float32 target.
    For the policy gradient: move (N,) int16 slot of the move played, advantage (N,) float32
    q(move) - V(s), behavior_prob (N,) float32 probability the actor gave the move played."""

    planes: np.ndarray
    slots: np.ndarray
    policy: np.ndarray
    value: np.ndarray
    move: np.ndarray
    advantage: np.ndarray
    behavior_prob: np.ndarray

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
) -> Samples:
    """One sample per position played. Value target:
    - "td": TD(lambda) along the game (`lam` 0: 1-step, 1: the discounted result),
    - "nstep": n-step TD along the game,
    - "max": the 1-ply backup max_a q(a) over every legal move.
    Policy target: softmax(q / tau) over every legal move. Policy-gradient advantage: the one-step
    q(move) - V(s), i.e. -gamma * V(s') (exact at a game end) minus the actor's V(s)."""
    parts = []
    for traj in trajs:
        if not traj.positions:
            continue
        values = np.array([p.value for p in traj.positions], dtype=np.float32)
        if value_target == "td":
            v = lambda_returns(values, traj.end_value, gamma, lam)
        elif value_target == "nstep":
            v = nstep_returns(values, traj.end_value, gamma, nstep)
        elif value_target == "max":
            v = np.array([p.q.max() for p in traj.positions], dtype=np.float32)
        else:
            raise ValueError(f"unknown value target {value_target!r}")
        policy = np.zeros((len(values), MAX_MOVES), np.float32)
        for row, p in enumerate(traj.positions):
            policy[row, : len(p.q)] = policy_targets(p.q, tau)
        parts.append(
            Samples(
                planes=np.stack([p.planes for p in traj.positions]),
                slots=np.stack([p.slots for p in traj.positions]),
                policy=policy,
                value=v,
                move=np.array([p.move for p in traj.positions], dtype=np.int16),
                advantage=np.array([p.q[p.move] - p.value for p in traj.positions], dtype=np.float32),
                behavior_prob=np.array([p.behavior_prob for p in traj.positions], dtype=np.float32),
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
        i = rng.integers(0, len(data), batch_size)
        return {
            "planes": torch.from_numpy(data.planes[i]),
            "slots": torch.from_numpy(data.slots[i].astype(np.int64)),
            "policy": torch.from_numpy(data.policy[i]),
            "value": torch.from_numpy(data.value[i]),
            "move": torch.from_numpy(data.move[i].astype(np.int64)),
            "advantage": torch.from_numpy(data.advantage[i]),
            "behavior_prob": torch.from_numpy(data.behavior_prob[i]),
        }
