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

See "Phase 2: a search-free engine" below. Decided 2026-12-07: no search at play
time; search and engines are allowed only to make training targets.

## Phase 2: a search-free engine

**Rule:** at play time the engine is one network evaluation per move (or a few
looped iterations of it). No search tree, no hand-written evaluation. Search,
Stockfish and Leela's self-play data are allowed at training time to produce
better targets. Training runs on a GPU.ai instance sized to the model.

### Architecture: square transformer + looped move refinement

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
   │   move↔move  (moves compete, threats vs defences)            │
   │   move↔square (each move "looks at" the board)               │
   │ + the initial embeddings re-injected every iteration         │
   └──────────────────────────────────────────────────────────────┘
             │
   per-move logit = prior + correction_t        board WDL from the square tokens
```

Why these choices:

- **Transformer over squares, not a CNN.** A 3×3 conv needs ~7 layers to span the
  board; sliders, pins and x-rays are long-range. Attention spans it in one layer.
  Leela moved from ResNets to transformers for this.
- **Bilinear 64×64 policy.** Same layout as `POLICY_SIZE`; Leela's attention policy
  head works the same way. It is also the T = 0 output of the loop.
- **Legal-move tokens, not a dense 64×64 grid.** ~35 legal moves per position vs
  4096 grid cells: ~100× cheaper attention. Moves still see the whole board.
- **Looped, weight-tied refinement ("think longer").** Trained with a random T per
  batch and a loss on every iteration's output (deep supervision), so every
  iteration count gives a usable answer. At play time T can go above the training
  maximum: recurrent "deep thinking" nets (Schwarzschild et al. 2021, Bansal et al.
  2022) extrapolate to harder problems with more iterations. Re-injecting the
  initial embeddings each iteration keeps the position from being forgotten.

Later: relative-position attention biases (Leela's smolgen), Elo / rule50 inputs,
a per-move WDL (Q) head once there are per-move targets, auxiliary heads
(opponent's reply, KataGo-style).

### Training targets

The target matters more than the architecture: trained on human games, the network
plateaus near human level whatever its shape. DeepMind's "Grandmaster-Level Chess
Without Search" (2024, a plain transformer, ~2895 Lichess blitz Elo against humans)
found per-move value prediction beat imitating the best move.

#### Role of the human DB

Use it for its **positions**, not its move labels.

- A short human-DB run only to check the LoopNet pipeline (Plan step 1). Not a
  strength step: it teaches human habits and human-level values that later stages
  must unlearn. AlphaZero found that starting from zero ended up stronger than
  starting from human games, given enough compute.
- The 13M games are a pool of realistic, varied positions: positions to label with
  an engine (stage A) and starting positions for self-play (stage C).

#### Why not plain self-play

Self-play only improves a network if something during training plays better than
the network. In AlphaZero that's MCTS: the search picks better moves than the raw
policy, and the network learns to copy it. Without search, self-play with a policy
gradient is slow and unstable for chess. Since play time is search-free, the
network has to learn what the search would find so it doesn't need to search when
it plays. That's also what the looped block is for.

From scratch it's also out of budget: AlphaZero used ~44M self-play games on
thousands of TPUs. Start self-play from a network that is already strong.

#### Stages

- **Stage A: Stockfish action values.** Most strength per dollar.
  - DeepMind released the dataset behind "Grandmaster-Level Chess Without Search"
    (ChessBench): ~10M Lichess games with a Stockfish score for every legal move.
    Believed Apache-2.0; check the license. Fits the per-move Q head directly.
  - Policy target: softmax over the per-move scores (or play the argmax of the Q
    head). The paper found per-move values beat imitating the best move.
  - Optionally add our own labels on human-DB positions: Stockfish multipv at low
    depth on cheap spot CPU VMs.
- **Stage B: Leela's public training data.** Zero-knowledge self-play (fits "no
  human heuristics"). Each position has a soft policy target (MCTS visit shares),
  a WDL target and plies-left. Needs a Rust converter from Leela's chunk format:
  map its 1858-move policy to our 64×64 + 72 layout and keep only the current
  position of its 8-position history (it is also side-to-move relative). Check the
  data's license. Combine with stage A or use only one; comparing A vs B vs A+B is
  a cheap, informative experiment.
- **Stage C: expert iteration (self-play with training-time search).** Search in
  Rust on top of the move generator, driven by our network; the network distills
  the search's improved targets. The only stage that can go past its teachers; do
  it last, starting from the stage A/B network.
  - **Gumbel AlphaZero** (Danihelka et al. 2022) instead of classic MCTS: still
    improves the policy with 8–32 simulations per move instead of hundreds.
    Matters on one GPU.
  - **Playout-cap randomization** (KataGo): most moves use a cheap search, ~25% a
    full search, and only full-search positions become policy targets. Several
    times more games for the same compute.
  - **Value target:** the search's value mixed with the game result. Much less
    noisy than one game's WDL.
  - **Opening diversity:** start games from random human-DB positions (or a book)
    and play the first moves with some temperature, so games don't all look alike.
  - **Anchoring:** keep a small share of stage A data in each batch, or a KL penalty
    toward the stage A/B model, so self-play doesn't drift or collapse early.
  - **Replay buffer** of the last N generations; promote a new network only if it
    beats the current one in a match (SPRT).

#### LoopNet-specific ideas

- **Tie the loop count T to search depth:** train iteration t against a search with
  more simulations as t grows, so "think longer" means "act like a bigger search".
- **Hard positions:** keep the positions where the raw policy and the search
  disagree most and oversample them. That's where a search-free engine loses games.
- **Lichess puzzles as training data** with forced-line targets, kept disjoint from
  the puzzles used for evaluation.
- **Per-move opponent-reply head (training only).** The loop never flips the board
  or plays a move: every iteration reruns attention over the same square and move
  tokens, from the side to move's view. Alternating sides would mean applying a
  candidate move and evaluating the child position, which is search and is ruled
  out at play time. Instead, give each move token an extra output that predicts the
  opponent's best reply to that move (a distribution over POLICY_SIZE, or
  from-square + to-square logits to keep it cheap). It is a training signal only,
  ignored at play time. It pushes the "what do they answer" reasoning into the
  move tokens.
  - Targets: in stage C the search tree has the replies for every expanded child.
    In stage A, label the reply with Stockfish (one extra search per child, so only
    on a subset of positions or on the top few moves). From game data you only get
    the reply to the move actually played, which is the KataGo-style auxiliary head
    listed under "Later".
  - Mask the loss to moves that have a target. Check that it helps with an ablation
    (puzzle accuracy vs T, with and without the head).

### Endgames: learning to mate

**Problem (2026-12-08).** The step 1 LoopNet checkpoint (human DB) won easily
against a human but could not mate with two rooks against a bare king: it shuffled
the rooks until a threefold repetition. Three causes, none of them "can't see ahead":

- **No mating technique in the data.** Over-the-board games end by resignation long
  before KRRK reaches mate, so the network has seen many "two rooks up" positions and
  almost no mating sequences.
- **Flat value.** The WDL target is "win" for almost every move in a won endgame, so
  nothing rewards getting closer to mate. DeepMind's searchless model had the same
  problem with Stockfish win-percentage targets ("indecisiveness" in won positions)
  and fell back to Stockfish there. **Stage A alone won't fix it.**
- **Deterministic argmax cycles.** If A→B→A looks equally good each time, it
  repeats. The repetition plane only says "seen before", and LoopNet doesn't use
  `rule50` yet.

**Rules for this.** At play time, exact checks are fine (mate in one, no stalemate,
no repetition, even a tablebase lookup); what's ruled out is search that can miss
moves (MCTS and the like). A tablebase lookup stays opt-in and off by default, so
matches measure the network on its own. In won endgames the goal is the **shortest
mate** (DTM), not just any win (DTZ).

#### Fixes

1. **Repetition filter in the UCI (now).** When the value head says the side to
   move is winning, skip moves that recreate a position already seen in the game,
   unless every move does. An exact 1-ply check like the existing mate-in-one and
   stalemate rules. Breaks the cycle; doesn't by itself make progress.
2. **DTM tablebases, our own, in Rust** (`rust/src/tablebase.rs` in the core crate,
   with a small command-line binary on top).
   - **Scope v1:** pawnless endgames up to 4 pieces: KQK, KRK, KBBK, KBNK, KRRK,
     KQQK, KQKR, KRKB, KRKN, KQKB, KQKN. Pawns (promotion chains) and 5 pieces later.
   - **Index:** stronger side's king folded into the a1–d1–d4 triangle (10 squares,
     8-fold symmetry) × 64 per other piece: 10 × 64³ ≈ 2.6M slots per side to move
     for 4 pieces. Invalid placements are marked. Identical pieces (KRR) waste half
     the slots; compact indexing later if needed.
   - **Values:** 1 byte per position: invalid, draw, or win/loss in n plies.
     The 50-move rule is ignored (like Gaviota).
   - **Algorithm:** forward iteration to a fixpoint, reusing the tested legal-move
     generator instead of writing an un-move generator. Pass 0 labels mates and
     stalemates; captures into a smaller endgame read that endgame's table (build
     smallest first). Each pass: win in n+1 if some move reaches a loss in n; loss in
     n+1 if every move reaches a win in ≤ n. Stop when a pass changes nothing; what's
     left is a draw. Seconds to minutes with rayon, tens of MB for 4 pieces. A true
     retrograde pass (un-move generation) only pays off for 5 pieces.
   - **Self-check:** longest mates must match the known values: KQK 10 moves,
     KRK 16, KBNK 33, KQKR 35.
   - **Python API:** `probe_dtm(fen)` and `best_moves(fen)`, for training labels, the
     mate test and the opt-in engine lookup.
3. **Endgame training games.** `.oxg` already supports a custom start FEN, so no
   format or loader change: pick a random winning position, play it out with the
   attacker choosing at random among the lowest-DTM moves and the defender playing
   the highest-DTM move, and write it as a game that ends in mate. Mix a small share
   (~5–10%) into every batch so the rest of the play doesn't regress. Across many
   games the random choice among equally fast mates becomes a soft target.
4. **Shortest-mate signal.** In a game that ends in mate, the plies left are
   `ply_count − ply`, so the loader can derive a moves-left target (Leela's MLH) or a
   discounted value `γ^plies_left` with no format change, for these games and for
   human games that end in mate.
5. **Mate-aware Q targets in stage A.** Non-mate move: win% from centipawns, as now.
   Mate in n: above every non-mate score and slightly lower as n grows (`1 − ε·n`,
   or its own class). Check first whether ChessBench keeps Stockfish's "mate in N";
   if it collapses mates to 100%, label a subset ourselves with Stockfish.
6. **Inputs.** `rule50` and a repetition count (not just "seen before") as LoopNet
   inputs. Only useful once some training signal penalizes cycling (fixes 3–5 or
   stage C, where repetitions and 50-move draws in won positions count as failures).

### Model size and GPU (GPU.ai)

| Step | Model | Purpose | GPU |
|---|---|---|---|
| 1 | ~5–10M params (d=256, 8 layers, T ≤ 4) | debug, ablations | L4 (24 GB) |
| 2 | ~25–50M (d=512, 12 layers) | first serious run on stage A/B data | L4 or A100 40GB |
| 3 | 100M+ | only if step 2 still improves with more data | A100 80GB / H100 |

Use on-demand instances: GPU.ai has no spot capacity for now. Checkpoints are saved
mid-epoch, so an interrupted run resumes with `--resume`. With 64-token transformers the data
loader can become the bottleneck: decode in Rust with several workers and give the
VM enough CPU and RAM. Each extra loop iteration costs inference time.

### Evaluation

- **Puzzle accuracy vs T** on the Lichess puzzle database, by puzzle rating. If hard
  puzzles improve as T goes 1 → 4 → 16, the loop is "seeing further". The key test.
- **Matches against Elo-limited Stockfish** (`scripts/elo_match.sh`).
- **Ablations at equal parameter count and compute:** looped vs non-looped, so a
  gain isn't just a bigger network.
- **Mate test.** Random KQK, KRK, KRRK and KBNK starting positions against a
  tablebase-perfect defender (highest-DTM move), network without the lookup. Track
  the mate rate (mate before the 50-move rule) and the excess length (moves to mate
  minus the DTM optimum). Run it on every new checkpoint so later stages don't
  regress.

### Plan

1. The model in PyTorch (`oxidenet.models.loopnet`), trained on the existing human
   data only to check the pipeline and compare with the MLP's top-1.
2. Stockfish action values (stage A, ChessBench) and/or the Leela data converter in
   Rust (stage B); first real run on an L4. Alongside it: the repetition filter, the
   Rust DTM tablebases, endgame training games and mate-aware targets (see
   "Endgames: learning to mate").
3. Puzzle evaluation and the T ablation.
4. Expert iteration (stage C) with Gumbel search, starting from the step 2 network.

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
