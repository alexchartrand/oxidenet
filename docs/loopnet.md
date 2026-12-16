# LoopNet: the supervised network

LoopNet predicts a move and a value from a position, trained by supervised learning on the `.oxg` game database.
It is ThinkNet's starting point: ThinkNet reuses its encoder and its policy as the prior (thinknet.md).

**Status.** loopnet/20261208-204016: d512, 12 encoder layers + a 2-layer looped block, 31.1M parameters, trained on
OTB games with both players ≥ 2100 plus 7% endgame games, moves-left head. 59.0% top-1 on the human move, 72.9% on
DeepMind's 10k puzzles, 2263 ± 22 Elo against Stockfish (results.md). The looped block does nothing (below), so
ThinkNet drops it.

## Output and heads

**Policy: a fixed head with a legal-move mask.** The legal moves are not an input. The network outputs one logit per
possible move (`POLICY_SIZE` = 64 × 64 from-to pairs, queen promotions included, plus 72 under-promotion slots;
squares relative to the side to move). Illegal moves are set to −∞ with `Game.legal_move_indices()` before the
softmax; the loss is cross-entropy against the move played. The network can only choose a legal move and spends no
capacity on the rules (as AlphaZero, Leela and Maia). Rejected: scoring a list of legal moves given as input
(variable length, slower, no gain).

Masked logits get no gradient, so the network never learns the rules: without the mask LoopNet's top move is legal
only 25% of the time (results.md, "Legality").

**Value:** win/draw/loss for the side to move, trained on the game result (`Batch.value`). It learns little from
results alone (value accuracy ~57%); ThinkNet needs better value targets (thinknet.md, "Grounding the training signal").

**Moves-left:** per legal-move token, trained on games that end in mate (see "Endgames").

## Input encoding

`core/src/encode.rs`: 18 planes from the side to move's point of view: our PNBRQK, their PNBRQK, castling rights (ours
K/Q, theirs K/Q), en passant square, repetition (position seen before). Black's moves are mirrored the same way in
`policy_index`, so the under-promotion block has 72 slots. `Batch` also carries `mover_elo`, `opponent_elo` (0 =
unrated) and `rule50` as scalars; the model doesn't use them yet.

Open: `rule50` and a repetition count as model inputs (backlog, "Endgames"); history planes; the time-control class
(needs the converter work under "Source data").

## Architecture

```
board planes (18×8×8)
      │
64 square tokens ── transformer encoder (N layers)
      │
      ├─ bilinear policy prior: logit(from→to) = q_from · k_to   (64×64 "free" from attention,
      │                         + a 3-way under-promotion offset per from-square)
      │
      └─ legal-move tokens: m = W_from·h_from + W_to·h_to + promo embedding
             │
             ▼
   ┌── looped block (shared weights, run T times) ───────────────┐
   │ joint attention over [64 square tokens + legal-move tokens]  │
   │ + the initial embeddings re-injected every iteration         │
   └──────────────────────────────────────────────────────────────┘
             │
   per-move logit = prior + correction_t        board WDL from the square tokens
```

- **Transformer over squares, not a CNN.** A 3×3 conv needs ~7 layers to span the board; sliders, pins and x-rays are
  long-range. Attention spans it in one layer (Leela moved from ResNets to transformers for this).
- **Bilinear 64×64 policy.** Same layout as `POLICY_SIZE`, like Leela's attention policy head.
- **Legal-move tokens, not a dense 64×64 grid.** ~35 legal moves vs 4096 cells: ~100× cheaper attention.
- **The looped block didn't work.** It was meant to "think longer" (weight-tied, random T per batch, a loss on every
  iteration, after the "deep thinking" nets of Schwarzschild 2021 and Bansal 2022). Puzzle accuracy is identical from
  1 to 8 iterations, and the policy and value are nearly the same with 0 iterations (98.3% same top move). Every
  iteration had the same target, the iteration-0 prior was trained to be the full answer, and re-reading the same
  position gives the loop no new information. ThinkNet's lines bring new information instead.

Later: relative-position attention biases (Leela's smolgen), Elo inputs.

## Training data: the human database

Use the human games for their **positions** more than their move labels. Trained on human moves, the network plateaus
near the level of the games whatever its shape: the supervised run checks the pipeline and gives ThinkNet a prior whose
lines make sense from day 1. The 13M games are a pool of realistic positions: roots for ThinkNet's training, start
positions for self-play, positions to label with an engine.

Filters today: `min_elo` only (2100 for LoopNet). No run has overfit so far; the limit is model size and data.

### What the Lumbras OTB database contains

Measured on 2026-12-04 from an evenly spaced sample of 50,106 of the 13,479,096 games in `LumbrasGigaBase_OTB.si5`:

| What | Share of games | Consequence |
|---|---|---|
| `%clk` / `%emt` clock comments | 0% | No clock-based filters (time scrambles can't be detected). |
| Any comment at all | ~0.03% | Nothing to mine from annotations. |
| `WhiteElo` / `BlackElo` | ~81% | ~19% of games have no Elo. Exclude them from Elo-conditioned training, or give them an "unknown Elo" input. |
| `TimeControl` tag | ~19% | Mostly `Classical` (8,620), then `Rapid` (439), `Blitz` (274), plus a few raw formats (`40/5400+30:1800+30`, `15+0`, ...). |
| `Mode=Correspondence` | ~10% | Often engine-assisted: not human OTB play. Possibly useful as stronger positions. |
| Event name mentions rapid / blitz | ~2% / ~1.8% | Fallback time-control signal when the tag is missing. Also blindfold (~0.2%) and simul (~0.04%). |
| `SourceQuality` tag (values -1, 1–5) | 100% | Meaning unknown (Lumbras-specific). Could be a sample weight. |

A time-control class can be derived as: `Mode=Correspondence` → correspondence; else the `TimeControl` tag; else
rapid/blitz keywords in the Event name; else unknown (treated as classical, the OTB default).

### Converter gap

`scid-convert` goes through `chess-scid-rw`'s `game_pgn`, which only emits the Seven Tag Roster plus `ECO`, Elos and
`FEN`. `game_blob::skip_extra_tags` reads past the other tags (`TimeControl`, `Mode`, `SourceQuality`, FIDE ids,
titles...) without keeping them. To use them:

1. `chess-scid-rw`: return the extra tags instead of skipping them.
2. `.oxg`: store the time-control class in the unused bits of the `flags` byte (bit 0 is the custom start position; a
   3-bit class fits in bits 1–3), so `PositionSet` can filter on it cheaply.
3. `Filter`: a time-control filter next to `min_elo`.

## Endgames: learning to mate

**Problem (2026-12-08).** LoopNet won easily against a human but couldn't mate with two rooks against a bare king: it
shuffled the rooks until a threefold repetition. Three causes, none of them "can't see ahead":

- **No mating technique in the data.** OTB games end by resignation long before mate.
- **Flat value.** The WDL target is "win" for almost every move in a won endgame, so nothing rewards getting closer to
  mate. DeepMind's searchless model had the same "indecisiveness" with Stockfish win-percentage targets.
- **Deterministic argmax cycles.** If A→B→A looks equally good each time, it repeats.

**Rules.** At play time exact checks are fine (mate in one, no stalemate, no repetition); a tablebase lookup stays
opt-in and off by default, so matches measure the network. In won endgames the goal is the **shortest mate** (DTM).

**Fixes:**

1. **Repetition filter in the UCI** (done): when the value says winning, skip moves that recreate an earlier position,
   unless every move does.
2. **DTM tablebases in Rust** (done, `core/src/tablebase.rs`, `tools/dtm-build`): pawnless, up to 4 pieces (KQK, KRK,
   KBBK, KBNK, KRRK, KQQK, KQKR, KRKB, KRKN, KQKB, KQKN); stronger king folded into the a1–d1–d4 triangle × 64 per
   other piece; 1 byte per position (invalid, draw, win/loss in n plies), 50-move rule ignored; forward iteration to a
   fixpoint with the legal-move generator, smallest endgames first. Checked against the known longest mates (KQK 10
   moves, KRK 16, KBNK 33, KQKR 35). Python: `Tablebase.probe_dtm(fen)`, `.best_moves(fen)`.
3. **Endgame training games** (done, `tools/endgame-gen`): random winning start, attacker among the lowest-DTM moves,
   defender the highest-DTM move, ends in mate; ~7% of each batch.
4. **Shortest-mate signal** (done): the moves-left head, trained on `log(1 + plies to mate)`; the UCI plays the fastest
   predicted mate among moves with policy ≥ 0.5 × the top move. A discounted value target was dropped: in human games
   it labels mated wins below resigned ones.
5. **Mate-aware Q targets** if stage A labels are used (thinknet.md): mate in n above every non-mate score.
6. **Inputs:** `rule50` and a repetition count, once a training signal penalises cycling.

Result: with the UCI filters every Elo-match win is a mate, but about a third of the draws still come from a lasting
≥ +3 lead, and the moves-left head didn't change that (results.md). ThinkNet's lines reach mates the prior misses; the
sandbox (thinknet.md) is where it was tested.

## Parked: human-like play

The first goal was a network that plays like a human of a given rating. Not pursued; the project went to the strongest
engine. The ideas, if it comes back:

- **Several good moves** are fine: cross-entropy learns the distribution. Top-1 on human moves tops out near 50–55%
  (Maia). Soft targets by merging positions on the Zobrist key, downweighting openings, label smoothing over legal moves.
- **Bad moves in the data:** volume averages them out; filters (correspondence, blindfold, simul, fast time controls,
  games under ~20 plies); **Elo conditioning** (the mover's Elo as input, a strength knob at play time; the main lever);
  weighting by result or by the value's advantage; engine relabelling.
