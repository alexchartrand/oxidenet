"""ThinkNet v1: a policy / value network that reads lines played on the real board (docs/brain.md,
"ThinkNet: thinking on the board").

    root position ── LoopNet (square transformer, `prior_iterations` looped) ──┬─ prior policy, prior value
                                                                              └─ root square + legal-move tokens
    K root lines of depth D (played outside the network, with the rules, following the prior), each
    split into B branches on the defender's top-B replies at ply 2 (B = 1: no branching):
        one memory token per (line, ply j) = pooled encoding of the position (square transformer)
            + its prior value from the rollout (root's point of view; exact if the line ended there)
            + result embedding + ply embedding + root-move rank embedding + branch embedding
            + the root move's token
    optionally every legal move's child (full width at ply 1): its value and result are added to the
        move's token
    reader transformer over [root squares, root legal moves, memory] ── final policy, final value, q per move

The reader's root tokens are the prior's final state (`reader_input` "refined") or the encoder's squares and the
legal moves built from them ("encoder"), which don't hold the prior's conclusion: the final policy is the prior's logits
plus the reader's correction in both cases.

The network never plays moves itself: `forward(x, legal)` is the prior alone (so code written for
LoopNet, such as the sandbox's 1-ply expansion, uses it unchanged) and `read(x, legal, lines)` runs the
reader on lines that the caller played (see `oxidenet.thinking.lines`). Playing a move isn't
differentiable; the lines and their values are data, the reader and the memory tokens are trained end
to end.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import nn, optim

from oxidenet.game import POLICY_SIZE

from .loopnet import LoopNet, _layer, pad_legal

NONE, ROOT_WINS, DRAWN, ROOT_LOSES = 0, 1, 2, 3
"""Line results, from the root side to move's point of view: the line goes on, or ended by the rules there."""


@dataclass
class Lines:
    """K lines of up to D plies from each of N roots. Ply j (0-based) is the position after j + 1 moves:
    the root move, then the policy's moves.

    planes: (N, K, D, NUM_PLANES, 8, 8) the line positions (any dtype; read as float).
    root_move: (N, K) long, policy index of line i's root move (relative to the root side), -1: no line.
    valid: (N, K, D) bool, the line reaches this ply.
    result: (N, K, D) long, NONE or the exact result (ROOT_WINS / DRAWN / ROOT_LOSES) if the line ended
        by the rules at this ply (the last valid ply of the line).
    value: (N, K, D) float, the position's value for its side to move (the prior's expected score, or
        the exact -1 / 0 at an end), as the rollout saw it.
    branch: B, the lines are K / B root moves times B branches: line l has root-move rank l // B and
        branch l % B (the defender's reply of that rank at ply 1; the ply-0 position is only valid in
        branch 0).
    child_slot, child_value, child_result: (N, M) full width at ply 1, or None: policy indices of the
        root's legal moves (-1 padding), the value of each child for the root side (the negated value
        for the child's side to move; exact if the child is over) and its result (NONE or an end)."""

    planes: torch.Tensor
    root_move: torch.Tensor
    valid: torch.Tensor
    result: torch.Tensor
    value: torch.Tensor
    branch: int = 1
    child_slot: torch.Tensor | None = None
    child_value: torch.Tensor | None = None
    child_result: torch.Tensor | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.valid.shape[1], self.valid.shape[2]

    def _replace(self, **changes) -> Lines:
        return Lines(**{f.name: changes.get(f.name, getattr(self, f.name)) for f in fields(self)})

    def to(self, device: torch.device | str) -> Lines:
        return self._replace(
            **{
                f.name: getattr(self, f.name).to(device)
                for f in fields(self)
                if isinstance(getattr(self, f.name), torch.Tensor)
            }
        )

    def shuffled(self) -> Lines:
        """Every root gets the lines of the next root in the batch (keeping its own root moves and
        children): the ablation that checks the reader uses what the lines found."""
        roll = lambda t: t.roll(1, dims=0)
        return self._replace(
            planes=roll(self.planes), valid=roll(self.valid), result=roll(self.result), value=roll(self.value)
        )


OPTIONAL_KEYS = ("mem_branch.", "child_value.", "child_result.", "reader_q.")
"""Parameters added after the first ThinkNet runs; zero-initialised (no effect), so older checkpoints
load without them."""


class ThinkNet(nn.Module):
    """Prior network (a LoopNet run for `prior_iterations`) plus a reader over K x D line positions."""

    def __init__(
        self,
        dim: int = 256,
        heads: int = 8,
        enc_layers: int = 6,
        reader_layers: int = 2,
        lines: int = 4,
        depth: int = 4,
        loop_layers: int = 0,
        prior_iterations: int = 0,
        ff_mult: int = 2,
        max_lines: int = 64,
        max_depth: int = 64,
        max_branch: int = 16,
        reader_input: str = "refined",
    ) -> None:
        super().__init__()
        if reader_input not in ("refined", "encoder"):
            raise ValueError(f"unknown reader input {reader_input!r}")
        self.reader_input = reader_input
        """The reader's root tokens: the prior's final state, or the encoder's output (see the module's docstring)."""
        self.lines = lines
        """Default number of root lines K (play and self-play; the reader accepts any K <= max_lines)."""
        self.depth = depth
        """Default line depth D (any D <= max_depth)."""
        self.prior_iterations = prior_iterations
        """Iterations of the base LoopNet's looped block in the prior (0: the bilinear prior and the
        square tokens alone). A warm start from a LoopNet uses the iterations it plays with."""
        self.base = LoopNet(dim=dim, heads=heads, enc_layers=enc_layers, loop_layers=loop_layers, iterations=1)

        self.mem_encoding = nn.Linear(dim, dim)
        self.mem_value = nn.Linear(1, dim)
        self.mem_result = nn.Embedding(4, dim)
        self.mem_ply = nn.Embedding(max_depth, dim)
        self.mem_line = nn.Embedding(max_lines, dim)
        self.mem_move = nn.Linear(dim, dim, bias=False)
        self.mem_type = nn.Parameter(torch.randn(dim) * 0.02)
        self.mem_branch = nn.Embedding(max_branch, dim)
        self.child_value = nn.Linear(1, dim)
        self.child_result = nn.Embedding(4, dim)
        for p in (self.mem_branch.weight, self.child_value.weight, self.child_value.bias, self.child_result.weight):
            nn.init.zeros_(p)

        self.reader = nn.ModuleList(_layer(dim, heads, ff_mult) for _ in range(reader_layers))
        self.reader_move = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
        self.reader_value = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 3))
        # The reader starts as the identity on the prior: zero corrections to the policy.
        nn.init.zeros_(self.reader_move[1].weight)
        nn.init.zeros_(self.reader_move[1].bias)
        # Auxiliary: each move's backed-up value. Last, so that the other weights don't depend on it for a given seed.
        self.reader_q = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
        nn.init.zeros_(self.reader_q[1].weight)
        nn.init.zeros_(self.reader_q[1].bias)

    # Prior (LoopNet's forward in eval mode, at `prior_iterations`).

    def _move_tokens(self, h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """(N, M, dim) tokens of the moves with policy indices idx (N, M), from the square tokens h."""
        b = self.base
        rows = torch.arange(h.shape[0], device=h.device)[:, None]
        return (
            b.move_from(h[rows, b.move_from_sq[idx]])
            + b.move_to(h[rows, b.move_to_sq[idx]])
            + b.promo_embed(b.move_promo[idx])
        )

    def _prior(self, x: torch.Tensor, legal: torch.Tensor):
        """Square tokens h (encoder output), padded legal moves idx (N, M) and pad mask, the initial tokens s0
        (squares and legal moves, from h alone) and the prior's final state z (both (N, 64 + M, dim); the same
        without iterations), per-move prior logits (N, M) and value logits (N, 3).
        Same computation as `LoopNet.refine` for its last iteration."""
        b = self.base
        h = b.squares(x)
        idx, pad = pad_legal(legal)
        s0 = torch.cat([h + b.token_type[0], self._move_tokens(h, idx) + b.token_type[1]], dim=1)
        key_pad = torch.cat([pad.new_zeros(x.shape[0], 64), pad], dim=1)
        z = s0
        for _ in range(self.prior_iterations):
            z = b.recall(torch.cat([b.state_norm(z), s0], dim=-1))
            for layer in b.loop:
                z = layer(z, src_key_padding_mask=key_pad)
        logits = b.prior(h).gather(1, idx) + b.move_head(z[:, 64:]).squeeze(-1)
        return h, idx, pad, s0, z, logits, b.value_head(z[:, :64].mean(1))

    @staticmethod
    def _scatter(idx: torch.Tensor, pad: torch.Tensor, move_logits: torch.Tensor) -> torch.Tensor:
        policy = torch.full((idx.shape[0], POLICY_SIZE), float("-inf"), device=idx.device)
        return policy.scatter_(1, idx, move_logits.float().masked_fill(pad, float("-inf")))

    def forward(self, x: torch.Tensor, legal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        """The prior: (policy logits (N, POLICY_SIZE), non-legal at -inf; value logits (N, 3); None for the
        moves-left head LoopNet may have). Same in training and eval mode."""
        _, idx, pad, _, _, logits, value = self._prior(x, legal)
        return self._scatter(idx, pad, logits), value, None

    # Reader.

    def _memory(self, h_root: torch.Tensor, lines: Lines, grad: bool) -> torch.Tensor:
        """(N, K * D, dim) memory tokens."""
        n, k, d = lines.valid.shape
        planes = lines.planes.reshape(n * k * d, *lines.planes.shape[3:])
        flat_valid = lines.valid.reshape(-1)
        enc = torch.zeros(n * k * d, h_root.shape[-1], device=h_root.device)
        if flat_valid.any():
            with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
                pooled = self.base.squares(planes[flat_valid].float()).mean(1)
            enc = enc.index_put((flat_valid.nonzero().squeeze(1),), pooled.to(enc.dtype))
        enc = enc.view(n, k, d, -1)

        # Root point of view: the opponent is to move at even plies (after 1, 3, ... moves).
        ply = torch.arange(d, device=h_root.device)
        sign = torch.where(ply % 2 == 0, -1.0, 1.0)
        value = (lines.value.float() * sign * lines.valid)[..., None]

        move_tok = self._move_tokens(h_root, lines.root_move.clamp(min=0))  # (N, K, dim)
        line = torch.arange(k, device=h_root.device)
        mem = (
            self.mem_encoding(enc)
            + self.mem_value(value)
            + self.mem_result(lines.result)
            + self.mem_ply(ply)[None, None]
            + self.mem_line(line // lines.branch)[None, :, None]
            + self.mem_branch(line % lines.branch)[None, :, None]
            + self.mem_move(move_tok)[:, :, None]
            + self.mem_type
        )
        return mem.view(n, k * d, -1)

    def _children(self, idx: torch.Tensor, lines: Lines) -> torch.Tensor:
        """(N, M, dim) the children's value and result, for the move tokens with policy indices idx."""
        n = idx.shape[0]
        slot = lines.child_slot
        value = torch.zeros(n, POLICY_SIZE, device=idx.device)
        result = torch.zeros(n, POLICY_SIZE, dtype=torch.long, device=idx.device)
        value.scatter_(1, slot.clamp(min=0), lines.child_value.float() * (slot >= 0))
        result.scatter_(1, slot.clamp(min=0), lines.child_result.long() * (slot >= 0))
        return self.child_value(value.gather(1, idx)[..., None]) + self.child_result(result.gather(1, idx))

    def read(
        self,
        x: torch.Tensor,
        legal: torch.Tensor,
        lines: Lines,
        memory: str = "normal",
        line_grad: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(prior policy logits, prior value logits, final policy logits, final value logits, q), policies
        (N, POLICY_SIZE) with non-legal moves at -inf, values (N, 3). q (N, POLICY_SIZE): the reader's estimate of each
        legal move's backed-up value (0 elsewhere), an auxiliary training output that never picks the move.

        memory: "normal"; "none" drops every memory token and the children; "shuffle" gives each root
        the lines of another root (ablations). line_grad False encodes the line positions without gradients (the
        encoder then learns only from the root; saves memory)."""
        h, idx, pad, s0, z0, prior_logits, prior_value = self._prior(x, legal)
        root = z0 if self.reader_input == "refined" else s0
        if memory == "shuffle":
            lines = lines.shuffled()
        elif memory not in ("normal", "none"):
            raise ValueError(f"unknown memory mode {memory!r}")
        n = x.shape[0]
        m = idx.shape[1]
        if memory != "none" and lines.child_slot is not None:
            root = torch.cat([root[:, :64], root[:, 64:] + self._children(idx, lines)], dim=1)
        tokens = [root]
        masks = [pad.new_zeros(n, 64), pad]
        if memory != "none" and lines.valid.shape[1] * lines.valid.shape[2] > 0:
            tokens.append(self._memory(h, lines, line_grad))
            masks.append(~lines.valid.reshape(n, -1))
        z = torch.cat(tokens, dim=1)
        key_pad = torch.cat(masks, dim=1)
        for layer in self.reader:
            z = layer(z, src_key_padding_mask=key_pad)
        moves = z[:, 64 : 64 + m]
        final_logits = prior_logits + self.reader_move(moves).squeeze(-1)
        move_q = self.reader_q(moves).squeeze(-1).float().masked_fill(pad, 0.0)
        q = torch.zeros(n, POLICY_SIZE, device=x.device).scatter_add_(1, idx, move_q)
        final_value = self.reader_value(z[:, :64].mean(1))
        return (
            self._scatter(idx, pad, prior_logits),
            prior_value,
            self._scatter(idx, pad, final_logits),
            final_value,
            q,
        )

    def load_state_dict(self, state, strict: bool = True, assign: bool = False):
        """As nn.Module's, but a checkpoint from before the OPTIONAL_KEYS parameters loads without them."""
        result = super().load_state_dict(state, strict=False, assign=assign)
        missing = [k for k in result.missing_keys if not k.startswith(OPTIONAL_KEYS)]
        if strict and (missing or result.unexpected_keys):
            raise RuntimeError(f"ThinkNet state dict: missing {missing}, unexpected {result.unexpected_keys}")
        return result

    def load_base(self, state: dict[str, torch.Tensor]) -> None:
        """Loads a LoopNet state dict into the prior network (strict but for a moves-left head, which
        ThinkNet doesn't use, and for the looped block if this prior has none)."""
        dropped = ("moves_left_head.",) if len(self.base.loop) else ("moves_left_head.", "loop.")
        state = {k: v for k, v in state.items() if not k.startswith(dropped)}
        self.base.load_state_dict(state)

    def compile_layers(self) -> None:
        """torch.compile, in place, every transformer layer (the encoder, the looped block and the reader): nearly all
        the compute. Layer by layer rather than the whole network: `forward` and `read` have data-dependent shapes
        (the move count, the valid line positions) that would break a whole-network graph into pieces. State dict
        keys don't change. Dynamic shapes: the batch and the number of move and memory tokens vary.

        Every layer shares one code object (`TransformerEncoderLayer.forward`), and each of inference, no-grad and
        training mode, with or without a padding mask, frozen or trainable weights, with or without autocast, needs its
        own graph: more than dynamo's default 8, past which the layers would silently run uncompiled."""
        import torch._dynamo

        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
        for layer in (*self.base.encoder, *self.base.loop, *self.reader):
            layer.compile(dynamic=True)

    def make_optimizer(self, lr: float | None = None) -> optim.Optimizer:
        """AdamW at peak learning rate `lr` (default 5e-4)."""
        return optim.AdamW(self.parameters(), lr=5e-4 if lr is None else lr, weight_decay=0.01)
