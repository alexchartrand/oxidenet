"""Search-free policy / value network: a transformer over the 64 squares, a bilinear 64x64 policy
prior, then a weight-tied block that refines the legal moves for T iterations (see docs/brain.md,
"Phase 2: a learned engine").

    board planes ── square transformer ──┬─ bilinear prior: logit(from->to) = q_from . k_to
                                         └─ legal-move tokens (from, to, promotion)
                                              │
                    looped block x T: joint attention over [64 squares + legal moves]
                                              │
                    per-move logit = prior + correction        board WDL from the squares
                    per-move moves-left (optional)

Iteration 0 is the prior alone. In training mode, T is drawn uniformly from 1..`iterations` for
each batch and the outputs of every iteration 0..T are returned stacked (deep supervision), so
any number of iterations gives a usable answer and play can use more than training did.
"""

from __future__ import annotations

import math

import torch
from torch import nn, optim

from oxidenet.game import NUM_PLANES, POLICY_SIZE

NUM_MOVE_SLOTS = 64 * 64
"""Policy indices below this are from * 64 + to (queen promotions included); the rest are under-promotions."""


def move_tables() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(from square, to square, promotion) of every policy index, squares relative to the side to move.
    Promotion: 0 none or queen, 1 knight, 2 bishop, 3 rook.

    Under-promotion slot k = 4096 + (file * 3 + direction) * 3 + piece, from (file, rank 7) to
    (file + direction - 1, rank 8). Slots pointing off the board are never legal; they are clamped."""
    frm = torch.empty(POLICY_SIZE, dtype=torch.long)
    to = torch.empty(POLICY_SIZE, dtype=torch.long)
    promo = torch.zeros(POLICY_SIZE, dtype=torch.long)
    i = torch.arange(NUM_MOVE_SLOTS)
    frm[:NUM_MOVE_SLOTS], to[:NUM_MOVE_SLOTS] = i // 64, i % 64
    k = torch.arange(POLICY_SIZE - NUM_MOVE_SLOTS)
    piece, file, direction = k % 3, k // 9, (k // 3) % 3
    frm[NUM_MOVE_SLOTS:] = 48 + file
    to[NUM_MOVE_SLOTS:] = (56 + file + direction - 1).clamp(56, 63)
    promo[NUM_MOVE_SLOTS:] = 1 + piece
    return frm, to, promo


def pad_legal(legal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(idx (N, M) policy indices of each position's legal moves, pad (N, M) True on the padding slots),
    from the (N, POLICY_SIZE) bool mask, M the largest move count. Legal moves come first in each row."""
    counts = legal.sum(1)
    m = max(int(counts.max()), 1)
    # sorted=True is needed: without it topk may return the m entries in any order, so padding (zeros)
    # could come before legal moves (ones). On CPU that happens from m = 66.
    idx = legal.float().topk(m, dim=1, sorted=True).indices
    return idx, torch.arange(m, device=legal.device) >= counts[:, None]


def _layer(dim: int, heads: int, ff_mult: int) -> nn.TransformerEncoderLayer:
    return nn.TransformerEncoderLayer(
        dim, heads, ff_mult * dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    )


class LoopNet(nn.Module):
    """Square transformer + looped legal-move refinement. Policy logits over POLICY_SIZE moves
    (non-legal moves at -inf), value logits over (win, draw, loss) for the side to move and, with
    `moves_left`, a moves-left estimate per legal move from its token (see `moves_left_plies`)."""

    def __init__(
        self,
        dim: int = 256,
        heads: int = 8,
        enc_layers: int = 6,
        loop_layers: int = 2,
        iterations: int = 4,
        ff_mult: int = 2,
        value_hidden: int = 128,
        loop_chunks: int = 4,
        moves_left: bool = False,
    ) -> None:
        super().__init__()
        self.iterations = iterations
        """Training: maximum iterations per batch. Eval: iterations run (can exceed the training maximum)."""
        self.loop_chunks = loop_chunks
        """Batches are sorted by legal-move count and refined in up to this many chunks, to cut padding."""
        self.min_chunk_size = 128
        """Smaller chunks would leave the GPU underused; small batches run as a single chunk."""
        self.dim = dim

        # Square transformer.
        self.embed = nn.Linear(NUM_PLANES, dim)
        self.pos = nn.Parameter(torch.randn(64, dim) * 0.02)
        self.encoder = nn.ModuleList(_layer(dim, heads, ff_mult) for _ in range(enc_layers))
        self.enc_norm = nn.LayerNorm(dim)

        # Bilinear policy prior, plus a (knight, bishop, rook) offset per rank-7 from-square.
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.underpromo = nn.Linear(dim, 3)

        # Legal-move tokens.
        self.move_from = nn.Linear(dim, dim)
        self.move_to = nn.Linear(dim, dim, bias=False)
        self.promo_embed = nn.Embedding(4, dim)
        self.token_type = nn.Parameter(torch.randn(2, dim) * 0.02)  # 0 square, 1 move

        # Looped block: the state is normalised, concatenated with the initial tokens
        # (re-injected every iteration) and projected back to `dim`.
        self.state_norm = nn.LayerNorm(dim)
        self.recall = nn.Linear(2 * dim, dim)
        self.loop = nn.ModuleList(_layer(dim, heads, ff_mult) for _ in range(loop_layers))

        # Read-outs, shared by every iteration.
        self.move_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
        self.value_head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, value_hidden), nn.GELU(), nn.Linear(value_hidden, 3)
        )
        self.moves_left_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1)) if moves_left else None

        frm, to, promo = move_tables()
        self.register_buffer("move_from_sq", frm, persistent=False)
        self.register_buffer("move_to_sq", to, persistent=False)
        self.register_buffer("move_promo", promo, persistent=False)
        under = torch.arange(POLICY_SIZE - NUM_MOVE_SLOTS)
        self.register_buffer("under_grid", frm[NUM_MOVE_SLOTS:] * 64 + to[NUM_MOVE_SLOTS:], persistent=False)
        self.register_buffer("under_offset", (under // 9) * 3 + under % 3, persistent=False)

    def squares(self, x: torch.Tensor) -> torch.Tensor:
        """(N, 64, dim) square tokens from the planes x (N, NUM_PLANES, 8, 8), before any legal-move input."""
        h = self.embed(x.flatten(2).transpose(1, 2)) + self.pos
        for layer in self.encoder:
            h = layer(h)
        return self.enc_norm(h)

    def prior(self, h: torch.Tensor) -> torch.Tensor:
        """(N, POLICY_SIZE) bilinear logits from the square tokens h (N, 64, dim)."""
        grid = (self.query(h) @ self.key(h).transpose(1, 2)).flatten(1) / math.sqrt(self.dim)
        offsets = self.underpromo(h[:, 48:56]).flatten(1)  # (N, 8 files * 3 pieces)
        under = grid[:, self.under_grid] + offsets[:, self.under_offset]
        return torch.cat([grid, under], dim=1)

    def readout(self, z: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """(per-move logits (N, M), value logits (N, 3), per-move moves-left (N, M) or None) from the
        joint state z (N, 64 + M, dim)."""
        moves = z[:, 64:]
        moves_left = None if self.moves_left_head is None else self.moves_left_head(moves).squeeze(-1)
        return prior + self.move_head(moves).squeeze(-1), self.value_head(z[:, :64].mean(1)), moves_left

    def forward(
        self, x: torch.Tensor, legal: torch.Tensor, iterations: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """x: (N, NUM_PLANES, 8, 8) planes. legal: (N, POLICY_SIZE) bool mask of the legal moves.

        Eval mode: (policy logits (N, POLICY_SIZE), value logits (N, 3), moves-left (N, POLICY_SIZE),
        0 for non-legal moves, or None without the head) after `iterations` (default self.iterations).
        Training mode: the same for every iteration 0..T stacked on a leading axis, (T + 1, N, POLICY_SIZE),
        (T + 1, N, 3) and (T + 1, N, POLICY_SIZE), T random in 1..self.iterations."""
        if self.training:
            steps = int(torch.randint(1, self.iterations + 1, ()))
        else:
            steps = self.iterations if iterations is None else iterations

        h = self.squares(x)

        # The move tokens are padded to the largest move count of each chunk. Sorting the batch by
        # move count first makes the chunks' counts similar, so far fewer padding tokens go through
        # the looped block (each position's result is unchanged: padding is masked out).
        chunks = max(1, min(self.loop_chunks, x.shape[0] // self.min_chunk_size))
        if chunks == 1:
            outputs = self.refine(h, legal, steps)
        else:
            order = legal.sum(1).argsort()
            parts = [self.refine(h[c], legal[c], steps) for c in order.tensor_split(chunks)]
            inverse = order.argsort()
            outputs = tuple(
                None if part[0] is None else torch.cat(part, dim=-2)[..., inverse, :] for part in zip(*parts)
            )
        if not self.training:
            outputs = tuple(None if o is None else o[-1] for o in outputs)
        policies, values, moves_left = outputs
        return policies, values, moves_left

    def refine(
        self, h: torch.Tensor, legal: torch.Tensor, steps: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Looped refinement of the legal moves, from the encoded squares h (N, 64, dim).

        Training mode: every iteration 0..steps stacked, (steps + 1, N, POLICY_SIZE) policy logits,
        (steps + 1, N, 3) value logits and (steps + 1, N, POLICY_SIZE) moves-left (None without the head).
        Eval mode: only the last iteration, (1, N, ...)."""
        n = h.shape[0]
        idx, pad = pad_legal(legal)

        rows = torch.arange(n, device=h.device)[:, None]
        moves = (
            self.move_from(h[rows, self.move_from_sq[idx]])
            + self.move_to(h[rows, self.move_to_sq[idx]])
            + self.promo_embed(self.move_promo[idx])
        )
        prior = self.prior(h).gather(1, idx)

        s0 = torch.cat([h + self.token_type[0], moves + self.token_type[1]], dim=1)
        key_pad = torch.cat([pad.new_zeros(n, 64), pad], dim=1)
        z = s0
        outputs = [self.readout(z, prior)]
        for _ in range(steps):
            z = self.recall(torch.cat([self.state_norm(z), s0], dim=-1))
            for layer in self.loop:
                z = layer(z, src_key_padding_mask=key_pad)
            outputs.append(self.readout(z, prior))

        if not self.training:
            outputs = outputs[-1:]
        policies, values, moves_left = [], [], []
        for move_logits, value, left in outputs:
            policy = torch.full((n, POLICY_SIZE), float("-inf"), device=h.device)
            policy.scatter_(1, idx, move_logits.float().masked_fill(pad, float("-inf")))
            policies.append(policy)
            values.append(value)
            if left is not None:
                full = torch.zeros((n, POLICY_SIZE), device=h.device)  # 0 for non-legal moves
                moves_left.append(full.scatter_(1, idx, left.float().masked_fill(pad, 0.0)))
        return torch.stack(policies), torch.stack(values), torch.stack(moves_left) if moves_left else None

    def make_optimizer(self, lr: float | None = None) -> optim.Optimizer:
        """AdamW at peak learning rate `lr` (default 5e-4)."""
        return optim.AdamW(self.parameters(), lr=5e-4 if lr is None else lr, weight_decay=0.01)
