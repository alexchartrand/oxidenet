# The engine brain: move-prediction network

Design notes for the neural network that predicts a move from a position, trained
on the `.oxg` game database.

## Goals

1. **Phase 1, human-like play.** Predict the move a human of a given strength would
   play, e.g. "plays like a 2200". Trained by supervised learning on the game DB.
2. **Phase 2, strongest engine.** Reuse the Phase 1 network as the starting point,
   then go past the level of the data with search, a value head and self-play or
   engine distillation.

Phase 1 work should not block Phase 2: the network shape (policy head + value
head, side-to-move encoding) is the same in both.

## Core setup

### Output: fixed policy head with a legal-move mask

The legal moves are **not** an input to the network. The network outputs one logit
per possible move (`POLICY_SIZE` = 64 × 64 from-to pairs, queen promotions included,
plus 72 under-promotion slots; squares are relative to the side to move). Before the softmax, illegal moves are set to −∞
using `Game.legal_move_indices()`. The loss is cross-entropy against the move
actually played.

- The network can only ever choose a legal move.
- It doesn't spend capacity learning the rules.
- This is what AlphaZero, Leela and Maia do.

Rejected alternative: feeding the list of legal moves as input and scoring each one.
Variable-length input, slower, no gain.

### Two heads

- **Policy head:** a distribution over moves (above).
- **Value head:** win/draw/loss for the side to move. The target is already in
  `Batch.value`. It helps Phase 1 (sample weighting, see below) and is essential for
  Phase 2 (search).

## Problem 1: more than one good move

Less of a problem than it looks. With softmax and cross-entropy the network learns
a probability distribution, not a single answer. If 40% of players play Nf3 and
35% play c4 in a position, the network learns roughly 40/35. For positions seen
only once it generalizes from similar ones. Each single target is noisy, but on
average it points at the true distribution.

What to do about it:

- **Metrics.** Track top-1 and top-3 accuracy. Top-1 on human games tops out around
  50–55% (Maia's range). That is the noise ceiling, not a bug.
- **Merge duplicate positions.** Group positions by Zobrist key across the DB and use
  the observed move distribution as a soft target. Matters most in the opening.
- **Downweight openings.** The start position appears in every game; without
  downweighting, the first ~10 plies take a large share of training and the network
  memorizes opening lines.
- **Label smoothing over legal moves only.** Spread a small amount of probability
  across the other legal moves, not across all `POLICY_SIZE` slots.
- **Search settles it at play time (Phase 2).** With the policy as the prior of a
  search (MCTS/PUCT), several good moves become several candidates worth exploring.

## Problem 2: bad moves in the data

From cheapest to most powerful:

1. **Volume.** Blunders are idiosyncratic and spread over many different moves;
   good moves are consistent. The most likely move of the learned distribution is
   often better than a typical move in the data.
2. **Better filters**, beyond `min_elo` (see "Source data" below for what the
   database actually allows):
   - drop correspondence games (~10% of the DB, often engine-assisted);
   - drop blindfold and simul games;
   - drop blitz and bullet games, or condition on time control instead;
   - drop games under ~20 plies (abandoned games, early resignations).

   Not possible with this DB: clock-based filters (no `%clk` data), and detecting
   losses on time.
3. **Elo conditioning (main Phase 1 lever).** Give the network the mover's Elo, and
   possibly the opponent's Elo and the time control, as inputs. It learns what a 1500
   move and a 2500 move look like. At play time, set the Elo you want. This fits the
   human-like goal directly, uses all the data instead of filtering most of it out,
   and gives a strength knob for free.
4. **Weight by result.** Upweight the winning side's moves, downweight the loser's.
   Crude (winners blunder too) but free: `value` is already in the batch.
5. **Advantage weighting with the value head.** Weight each move by how much it
   improved the predicted value, e.g. `w = exp(β · (V(s') − V(s)))`, so bad moves get
   a weight near 0. The offline-RL version of "learn from the games but trust good
   moves more". Better suited to Phase 2 than to human-like play.
6. **Engine relabeling (Phase 2).** Run Stockfish (multipv, low depth) on a subset
   of positions. Either drop moves losing more than ~150 centipawns, or replace the
   target with a softmax over Stockfish evals. The strongest fix and the most
   expensive. Leaning on it heavily means learning Stockfish rather than the DB.

For Phase 1, keep the bad moves that are typical of a rating (that's part of
"human-like"), and only remove noise that isn't about chess skill: abandoned games,
fast time controls, and non-human or unusual play (correspondence, blindfold, simul).

**Ceiling.** Pure imitation plateaus near the level of the games. Getting past it
takes search plus self-play reinforcement learning (Leela's path) or engine
distillation. That's Phase 2.

## Input encoding

**Implemented** (`rust/src/encode.rs`): 18 planes from the side to move's point of
view: our PNBRQK, their PNBRQK, castling rights (ours K/Q, theirs K/Q), en passant
square, repetition (position seen before). `policy_index` mirrors black's moves the
same way, so the under-promotion block shrank to 72 slots (no color dimension).
`Batch` also carries `mover_elo`, `opponent_elo` (0 = unrated, raw, normalize in the
model) and `rule50` (half-move clock) as scalar inputs. Still open: history planes and
the time-control class (needs the converter work below).

Original proposal:

- **Encode from the side to move.** When black is to move, mirror the ranks and swap
  colors, so the network learns one perspective instead of two. Policy indices must
  be mirrored the same way (and un-mirrored at play time).
- **Add the missing state planes:** 4 castling-rights planes and 1 en passant plane.
  Optionally a 50-move-rule plane and a repetition plane. The legal-move mask
  enforces legality but the network can't see why a move is (il)legal or what the
  position's rights are without these.
- **History planes (optional).** The last few positions help human-move prediction
  (Maia uses them) and let the network see repetitions.
- **Scalar inputs for conditioning:** mover's Elo (normalized), optionally opponent's
  Elo and a time-control class.

## Data pipeline changes

- Add to `Batch`: `weight` (per-sample weight), `mover_elo`, and later `opponent_elo`
  and time-control class.
- Add the extra state planes and the side-to-move flip in the Rust encoder.
- Split train/validation **by game**, not by position, so neighbouring plies of one
  game don't leak into validation.
- Optional: an aggregation pass that merges positions by Zobrist key for soft targets
  and opening downweighting.

## Plan

### Phase 1: human-like

1. Policy head with the legal-move mask, plus a value head. Side-to-move encoding
   with castling and en passant planes.
2. Elo conditioning and per-sample weights (`weight`, `mover_elo` in `Batch`).
3. Noise filters: short games, correspondence, blindfold, simul, and fast time
   controls. Needs the converter changes described under "Source data".
4. Evaluate: top-1/top-3 accuracy per Elo bucket (does the 1500 setting predict
   1500 players better than the 2500 setting does?), then real games.

### Phase 2: strongest

1. Search (MCTS/PUCT) with the policy as prior and the value head as evaluation.
2. Measure strength against Stockfish at fixed skill levels.
3. Push past the data: Stockfish-labeled subset as soft targets and/or self-play
   reinforcement learning starting from the Phase 1 weights.

## Source data: what the Lumbras OTB database contains

Measured on 2026-12-04 from an evenly spaced sample of 50,106 of the 13,479,096
games in `LumbrasGigaBase_OTB.si5`:

| What | Share of games | Consequence |
|---|---|---|
| `%clk` / `%emt` clock comments | 0% | No clock-based filters (time scrambles can't be detected). |
| Any comment at all | ~0.03% | Nothing to mine from annotations. |
| `WhiteElo` / `BlackElo` | ~81% | ~19% of games have no Elo. Exclude them from Elo-conditioned training, or give them an "unknown Elo" input. |
| `TimeControl` tag | ~19% | Mostly `Classical` (8,620), then `Rapid` (439), `Blitz` (274), plus a few raw formats (`40/5400+30:1800+30`, `15+0`, ...). |
| `Mode=Correspondence` | ~10% | **Important.** Correspondence games are often engine-assisted. Exclude from Phase 1 (not human OTB play). Possibly useful in Phase 2. |
| Event name mentions rapid / blitz | ~2% / ~1.8% | Fallback time-control signal when the tag is missing. Also blindfold (~0.2%) and simul (~0.04%): exclude. |
| `SourceQuality` tag (values -1, 1–5) | 100% | Meaning unknown (Lumbras-specific). Worth looking up; could be a sample weight. |

So most games have no explicit time control, but in an OTB database the default is
classical. A time-control class can be derived as: `Mode=Correspondence` →
correspondence; else the `TimeControl` tag; else rapid/blitz keywords in the Event
name; else unknown (treated as classical).

### Converter gap

`scid-convert` goes through `chess-scid-rw`'s `game_pgn`, which only emits the Seven
Tag Roster plus `ECO`, Elos and `FEN`. `game_blob::skip_extra_tags` reads past all the
other tags (`TimeControl`, `Mode`, `SourceQuality`, FIDE ids, titles...) without
keeping them. To use them:

1. `chess-scid-rw`: return the extra tags instead of skipping them (e.g. include them
   in the PGN output).
2. `.oxg`: store the time-control class in the record, e.g. in the unused bits of the
   `flags` byte (bit 0 is the custom start position; a 3-bit class fits in bits 1–3),
   so `PositionSet` can filter on it cheaply.
3. `Filter`: add a time-control filter next to `min_elo`.
