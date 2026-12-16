# Backlog

Open work first, the current focus at the top; finished items are summarised in "Done" at the end. Done items keep
the commands and module names of their time; docs/results.md starts with the old → new table.

## 1. ThinkNet: ground the targets (phase 2d, GPU.ai)

See thinknet.md, "Grounding the training signal". The loop prior → lines → value head → target → prior has no outside
check: the only outside signals are the human move and the human result. The reader already fits its target
(reader8: gap 0.0007), and with more generations the prior drifts below the LoopNet's and its targets with it
(phase 2c). So the targets are the limit. Item 1 decides between items 3 and 4.

Current setup: `configs/thinknet/phase2c.yaml` with no-loop (`model.loop_layers=0 model.prior_iterations=0`, 4 reader
layers, q loss), K = 4, D = 4, B = 1, `--wide`, 10 generations. The backup target's argmax is a hand-built backup: a
training target and a diagnostic only, never the move picker at play time (the reader picks).

The reading used for every run (regret against Stockfish on 3000 roots, 849 balanced, and DeepMind's 10k puzzles):

    uv run --with chess python scripts/experiments/thinker_stockfish_check.py runs/best.pt <gen.pt ...> \
        --roots runs/chess-branch/result2.json --device cuda \
        --stockfish ~/.local/opt/stockfish/stockfish/stockfish-linux-x86-64-universal --workers 8 \
        --cache runs/phase2b/sf_moves.json --puzzles data/puzzles.csv --out runs/<phase>/check.json

- [ ] **1. Split the target's error** (no training, ~1 h): extend `thinker_stockfish_check.py` (or a new script) to
  compute the target's regret with Stockfish's evaluation at the line ends instead of the value head, and with
  K = 8 or D = 8 lines, on the same 3000 roots and on puzzles. Reading: how much of the target's regret (0.045 for
  no-loop) is the value head, how much the lines' width and depth. Stockfish leaves much better: ground the value
  (items 3, 6). Not much better: a stronger improvement step (item 4).
- [ ] **2. Stop going backwards.** Hold the prior (more `freeze_prior` generations, a KL to the LoopNet's prior, or the
  prior frozen throughout), or build the targets with a target network (a copy refreshed every N generations, or a
  Polyak average). Gate each generation: promote it only if its prior's regret against Stockfish on a fixed root set
  isn't worse than the current one's (or it wins a match). 10 generations, no-loop, two seeds. Pass: the prior no
  worse than the LoopNet's and lower thinker regret than b1.
- [ ] **3. On-policy outcomes** (needs section 2's actor): self-play games to the end from OTB positions, most moves by
  the prior with the 1-ply wide check, ~25% thought about (playout-cap randomization; only those train the policy).
  Value target λ·z + (1 − λ)·q (Leela's `q_ratio`), z the result of our own game. Deblunder: where the value
  collapses, re-think the position with a big budget (or Stockfish), train it on that target, and stop z at the
  blunder for the positions before it. Few positions per game (AlphaGo: one), so the value doesn't memorise results.
- [ ] **4. Training-time Gumbel search as the expert** (Danihelka 2022, 16–32 simulations, driven by the thinker's
  network): its target softmax(logits + σ(completed Q)) replaces the 4 × 4 lines' target. Play time stays the
  learned thinker. Compare with the current target in item 1's check first (no training).
- [ ] **5. Adversarial roots:** prioritise roots where V and the eventual outcome (or Stockfish's E) disagree most.
  Later, an exploiter (AlphaStar): a copy trained only to beat the frozen main network, scored by game results.
- [ ] **6. Control:** 10 generations with Stockfish values at the line ends (training only). If the prior still
  drifts with good leaves, the trainer or the architecture is at fault; if not, the signal is.
- [ ] **7. Value encoding** (from 2a): the WDL encoding of z teaches a balanced position as a sure draw; may be why
  the held-out result loss stays above the LoopNet's (0.91 vs 0.84).

## 2. Self-play infrastructure (step 4, GPU.ai)

Needed by item 1.3. Thinking runs at ~48 roots/s, Python-bound (move generation and the line loop), too slow for
whole games: the actor and the line loop move to Rust, with batched network calls.

- [ ] **Self-play actors in Rust** with batched inference (~1000 games in parallel),
  start positions from random human-DB positions, temperature and noise.
- [ ] **Learner + replay buffer** of the last generations, a small anchor share of
  supervised data. Value target λ·z + (1 − λ)·q with deblunder, playout-cap randomization
  (item 1.3).
- [ ] **Gated promotion:** a new network replaces the current one only if it wins a
  match (SPRT).

## 3. ThinkNet after the targets

- [ ] **Puzzle labels** (phase 3): continue the winning run with the puzzles' forced lines as labels: CE on the
  solver's moves, and on the defender's moves too (teaches the prior the refutations the lines must explore).
  With vs without, on the held-out puzzles and DeepMind's 10k.
- [ ] **Elo** (phase 4): match of the best thinker against Stockfish near 2300 (LoopNet: 2263), after checking
  the thinking time per move fits 10+0.1.

## 4. Endgames: learning to mate

See loopnet.md, "Endgames: learning to mate". The work so far was on LoopNet; ThinkNet has no moves-left head.

- [ ] **Mate test for full-chess checkpoints** (mate rate and excess length vs DTM, perfect defender): the sandbox's
  `mate_test` (`oxidenet/sandbox/evaluate.py`) as a script for LoopNet / ThinkNet checkpoints, run on every new one.
- [ ] **Moves-left targets for every legal move** in endgame positions from the DTM tablebases (today only the move
  played is trained, so the head has never seen bad moves). For ThinkNet, the head first.
- [ ] **Encoder inputs:** `rule50` and a repetition count.
- [ ] **Opt-in tablebase lookup in the UCI** (off by default).
- [ ] **Stage A:** check whether ChessBench keeps "mate in N"; mate-aware Q targets (also for item 1.6).

## 5. Performance

The Rust core's `make_move` / `unmake_move` is already cheap (a few bitboard ops,
mailbox access, L1-resident Zobrist table). The main cost today is crossing the
Python ↔ Rust boundary once per move. Items are ordered by expected payoff; the
Python boundary items matter less once section 2 moves the actor to Rust.

### Python boundary

- [ ] **Batch APIs across FFI.** Add calls that do many moves per crossing, e.g.
  `Game.play_moves(list[str])`, `Game.from_moves(fen, moves)`, and a replay function
  that returns an `(N_plies, 12, 8, 8)` array for a whole game in one call. Today each
  `make_move("e2e4")` pays PyO3 dispatch, string conversion, UCI parsing and duplicate
  validation lookups — likely 10–50× the cost of the move itself.
- [ ] **Release the GIL / parallelise `encode_batch`.** Wrap the work in
  `py.allow_threads` and/or use rayon over games for large batches
  (`core/src/python.rs`).
- [ ] **Avoid per-move `String` allocations** in `moves()` and `unmake_move()` where a
  batched or index-based alternative fits.

### Core make/unmake (`core/src/game.rs`, `core/src/board.rs`)

- [ ] **`Board::move_piece(from, to)`.** XOR `from_bb | to_bb` into the piece and color
  bitboards in one step and update the mailbox. Replaces `take(from)` + `place(to)`,
  which re-reads the mailbox for a piece already known.
- [ ] **Put on a known-empty square.** `Board::put` always calls `remove(sq)` first, even
  though `make_move` has already cleared the destination when handling the capture.
  Add a variant that skips it.
- [ ] **Zobrist delta.** Update the key with `Z[piece][from] ^ Z[piece][to]` alongside
  `move_piece`.
- [ ] **`history.reserve(...)`** on game creation (or reuse the allocation) to avoid
  regrowth during long replays.

### Build

- [ ] Add `.cargo/config.toml` with `-C target-cpu=native` (or `x86-64-v3`) for
  `tzcnt`/`popcnt` now and BMI2 `pext` later.

## 6. Later

- [ ] **Network-chosen branches:** the network picks which opponent replies to branch on (the
  prior's top B is built, `thinking.branch`).
- [ ] **Learned expansion and halting:** the reader picks which line to extend next and
  when to stop, trained with RL (reward: improvement of the final decision).
- [ ] **Sandbox value targets:** n-step / TD(λ) with the lookahead actor, against `max` (TD(0) with the raw policy
  acting didn't start). Related to KataGo's short-horizon value targets (thinknet.md).
- [ ] **Tablebases:** pawn endgames (promotion chains), 5 pieces with a true retrograde pass (on the VM).
- [ ] **Tablebases:** compact indexing for identical pieces (KRRvK, KBBvK, KQQvK). Index the pair as an unordered set
  (64·63/2 = 2016 slots instead of 4096) so each position is stored once. About half of those tables is wasted
  today; worth doing with 5 pieces or if the saved files get large.

## Done

Details and numbers in results.md.

### Move generation

- Fancy magic bitboards for sliders, attack tables for the other pieces (`core/src/magic.rs`).
- Legal moves generated directly with check and pin masks; fixed-size stack move list; 16-bit move encoding.
- `perft` tests (deep runs: `cargo test --release -- --ignored`) and a `criterion` benchmark (`cargo bench`).

### Endgames

- Repetition filter in the UCI: when winning, skip moves that repeat an earlier position.
- DTM tablebases, pawnless, up to 4 pieces (`core/src/tablebase.rs`), with self-check tests on the longest mates,
  the `dtm-build` binary (`cargo run --release -j 2 -p dtm-build -- data/tablebases`, 22 tables, ~1.5 min) and
  Python bindings (`Tablebase.probe_dtm`, `.best_moves`).
- Endgame game generator `endgame-gen` (tablebase-perfect games ending in mate, `--long-mates`), mixed into training
  with `--endgames --endgame-fraction`.
- `mate_plies` label on games that end in mate, and a moves-left head used by the UCI to pick the fastest mate.
- Dropped: a discounted value target (labels mated wins below resigned ones in human games).

### ThinkNet step 1: endgame sandbox

- Batched self-play actor (`--act prior|lookahead`), replay buffer, TD value targets (`td`, `nstep`, `max`: `max`
  with the lookahead actor is the one that starts), the 1-ply policy-improvement target, the generate → train loop
  with a DTM curriculum, tablebase evaluation per generation (`oxidenet.sandbox`).
- Policy gradient vs the 1-ply target: the 1-ply target wins; on-policy policy gradient collapses into repetition draws.

### ThinkNet step 2: ThinkNet v1 in the sandbox

- The model (`oxidenet.models.thinknet`): encoder, K lines of depth D, memory tokens, reader.
- Self-amplification targets (`1ply|budget|mix`), lines encoded under `no_grad` (2.3× faster).
- Ablation: the reader uses its memory (mate 97% → 69% without it), but with 1-ply or budget targets depth beyond
  D = 2 is unused.
- Depth pays with the backup target, `--wide` (mate in 1 at 100%) and `--branch 2` (D = 4 beats D = 1 by 7 to 20
  points); the gain is from training, not from more lines at play time.
- Branching helps in the sandbox because B = 1 gives an optimistic target at defender-to-move roots; in real chess
  a min over the replies overcorrects and a prior-weighted mean is the backup that helps.

### ThinkNet step 3: full chess

- Phase 0: `--branch-backup mean`; ThinkNet in the UCI and the puzzle eval (`--lines --depth --branch --wide
  --memory`); the full-chess trainer (`thinktrain`, now `oxidenet train thinknet`); the puzzle training set
  (`scripts/build_puzzle_set.py`).
- Phase 1: the backup target beats the prior on puzzles (85.2% at D = 4, B = 2 mean, vs 73.3%; D = 8 is worse);
  ~48 roots/s thinking, ~3.2 min per generation.
- Phase 2a: target prior × exp(q / 0.2) with z = mean q, a frozen warm-up, anchors on fresh OTB positions and puzzle
  roots for the policies only (`--no-puzzle-value`): stops the collapse and the value inflation; thinker 85.6% on
  puzzles.
- Phase 2b: the Stockfish check (`thinker_stockfish_check.py`); thinking helps a little on ordinary positions;
  B = 1 ties B = 2, so B = 1.
- Phase 2c: the looped block isn't needed; z0 as the reader's input changes nothing; the q loss is the lever
  (+2.0 puzzle points); no-loop ties encoder-q and is 18% faster (kept); reader8 fits its target almost exactly, so
  the targets are the limit; 20 generations and two seeds: no gain over 10, the prior drifts, seeds differ as much as
  the models.

### Answered or dropped

- Read b1 at D = 1, 2, 8 with `--branch 1`: b1 is superseded by no-loop; depth is part of item 1.1.
- Close the gap between the thinker and its target: reader8 closed it (0.0007); the targets are the limit.
- 10 more generations of the winner: the 20-generation runs answered it (the prior drifts).
- B = 2 min: its target is worse than B = 1's on ordinary positions, and branching tied.
- UCI and puzzle eval with `--lines K --depth D`: built in phase 0.
- Branching for the target only, branching the attacker again at ply 4, adaptive reply sets (sandbox).
