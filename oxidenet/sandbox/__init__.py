"""ThinkNet step 1: the endgame sandbox (docs/brain.md, "ThinkNet: thinking on the board").

A tiny network learns to mate in KRK, KQK and KRRK from zero by self-play, with TD value targets and
a 1-ply policy-improvement target, measured against the DTM tablebases after every generation.
Step 2: the same loop with a ThinkNet (`--model thinknet --act thinker`), which reads K lines of depth
D played on the board (`thinker`); `ablation` checks that it uses them.

    uv run python -m oxidenet.sandbox --generations 20

Value convention: V(s) is the expected score for the side to move, the target for V(s) is -gamma * V(s')
for the position s' after the move, a checkmated side to move is worth exactly -1 and a draw 0. A mate
in n plies is then worth gamma^n (see `exact_value`).
"""

from .actor import Position, Trajectory, expand, play_games, run_net
from .buffer import ReplayBuffer, Samples, make_samples
from .evaluate import mate_test, thinker_chooser, value_metrics
from .positions import ENDGAMES, exact_value, random_positions
from .targets import lambda_returns, nstep_returns, policy_targets
from .thinker import LineArrays, Thought, play_lines, think

__all__ = [
    "ENDGAMES",
    "LineArrays",
    "Position",
    "ReplayBuffer",
    "Samples",
    "Thought",
    "Trajectory",
    "exact_value",
    "expand",
    "lambda_returns",
    "make_samples",
    "mate_test",
    "nstep_returns",
    "play_games",
    "play_lines",
    "policy_targets",
    "random_positions",
    "run_net",
    "think",
    "thinker_chooser",
    "value_metrics",
]
