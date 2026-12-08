# Backlog

## Performance

The Rust core's `make_move` / `unmake_move` is already cheap (a few bitboard ops,
mailbox access, L1-resident Zobrist table). The main cost today is crossing the
Python ↔ Rust boundary once per move. Items are ordered by expected payoff.

### Python boundary

- [ ] **Batch APIs across FFI.** Add calls that do many moves per crossing, e.g.
  `Game.play_moves(list[str])`, `Game.from_moves(fen, moves)`, and a replay function
  that returns an `(N_plies, 12, 8, 8)` array for a whole game in one call. Today each
  `make_move("e2e4")` pays PyO3 dispatch, string conversion, UCI parsing and duplicate
  validation lookups — likely 10–50× the cost of the move itself.
- [ ] **Release the GIL / parallelise `encode_batch`.** Wrap the work in
  `py.allow_threads` and/or use rayon over games for large batches
  (`rust/src/python.rs`).
- [ ] **Avoid per-move `String` allocations** in `moves()` and `unmake_move()` where a
  batched or index-based alternative fits.

### Core make/unmake (`rust/src/game.rs`, `rust/src/board.rs`)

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

### Move generation

- [x] Precomputed attack tables for knights, kings and pawns; magic or PEXT bitboards
  for sliders. (Fancy magics in `rust/src/magic.rs`; PEXT still an option with BMI2.)
- [x] Generate legal moves directly using check and pin masks, rather than
  make → test king in check → unmake.
- [x] Fixed-size stack move list (~256 entries) instead of `Vec`.
- [x] Compact 16-bit move encoding (6 from + 6 to + 4 flags) so en passant, castling
  and promotion are explicit instead of inferred in `make_move`.
- [x] `perft` tests against the standard positions (deep runs:
  `cargo test --release -- --ignored`).
- [x] `criterion` benchmark for speed tracking: `cd rust && cargo bench` (`benches/movegen.rs`).

## Endgames: learning to mate

See brain.md, "Endgames: learning to mate". Ordered by dependency.

- [x] **Repetition filter in the UCI** (`src/oxidenet/uci.py`). When the value head
  says the side to move is winning, skip moves that recreate an earlier position of
  the game, unless every move does. Test with a KRRK position that cycled.
- [x] **DTM tablebase generator** (`rust/src/tablebase.rs`, core crate). Pawnless,
  up to 4 pieces, index with the stronger king in the a1–d1–d4 triangle, 1 byte per
  position, forward iteration to a fixpoint with the legal-move generator, smallest
  endgames first so captures can read the smaller table. Build with `-j 2`.
- [x] **Tablebase self-check tests.** Longest mates: KQK 10, KRK 16, KBNK 33, KQKR 35
  moves; a few spot positions (mate, stalemate, draw by insufficient material after
  a capture).
- [x] **Command-line binary** to build and save the tables (one file per endgame,
  e.g. `KRRvK.dtm`): `rust/tools/dtm-build`, e.g. `cargo run --release -j 2 -p dtm-build
  --manifest-path rust/Cargo.toml -- output/tablebases` (all 22 tables, ~1.5 min, 101 MB).
- [x] **Python bindings:** `Tablebase(path).probe_dtm(fen)` and `.best_moves(fen)`
  (`rust/src/python.rs`, `_core.pyi`).
- [x] **Endgame game generator → `.oxg`.** Random winning start position (custom
  FEN), attacker picks at random among the lowest-DTM moves, defender plays the
  highest-DTM move, ends in mate. `rust/src/endgame.rs` + `rust/tools/endgame-gen`:
  `cargo run --release -j 2 -p endgame-gen --manifest-path rust/Cargo.toml --
  output/tablebases output/endgames.oxg --games 100000` (11 endgames in turn, random
  symmetry and attacking color, ~5 s, 2.2M positions, 9 MB; `--seed` reproduces a file).
  Start positions are uniform over table positions, so KRRvK / KQQvK games are short
  (avg 8 / 4 plies); `--long-mates` draws the mate length uniformly first (KRRvK 14,
  KQQvK 9 plies on average, but KRvK and KBNvK get shorter).
- [x] **Mixing endgame games into training** (~5–10% of each batch).
  `--endgames output/endgames.oxg --endgame-fraction 0.07` (`OxgDataset(extra=...)`):
  the last 7% of every training batch, cycled through the file; validation stays on
  `--data`. Typically with `--init-from` a trained checkpoint.
- [x] **`mate_plies` label.** `PositionSet` flags games that end in checkmate at load
  (replays decisive games, in parallel) and each sample gets `mate_plies` (plies to mate
  counting the move played, 0 otherwise).
- Dropped: a discounted value target (γ^(mate_plies − 1) on the win). In human games it
  labels mated wins lower than resigned ones, and γ closer to 1 shrinks the shortest-mate
  signal by as much as the inconsistency; the moves-left head replaces it.
- [x] **Moves-left head** (`--moves-left-weight`, default 0.1, 0 = no head). Per move:
  LoopNet reads it from each legal-move token, the MLP has a `POLICY_SIZE` linear
  output. Trained on the move played in games that end in mate: Huber loss on
  `log(1 + plies to mate after the move)`. In the UCI, when winning at temperature 0,
  the fastest predicted mate among moves with policy ≥ 0.5 × the top move
  (`MOVES_LEFT_MARGIN`). Runs from before it resume without the head; `--init-from`
  adds a fresh one.
- [ ] **Moves-left targets for every legal move** in endgame positions from the DTM
  tablebases (today only the move played is trained, so the head has never seen bad moves).
- [ ] **Mate test** (mate rate and excess length vs DTM, perfect defender) as an
  evaluation script, run on every checkpoint.
- [ ] **Opt-in tablebase lookup in the UCI** (off by default).
- [ ] **Stage A:** check whether ChessBench keeps "mate in N"; mate-aware Q targets.
- [ ] **LoopNet inputs:** `rule50` and a repetition count.
- [ ] **Later:** pawn endgames (promotion chains), 5 pieces with a true retrograde
  pass (on the VM).
- [ ] **Later:** compact indexing for identical pieces (KRRvK, KBBvK, KQQvK). Index
  the pair as an unordered set (64·63/2 = 2016 slots instead of 4096) so each
  position is stored once. About half of those tables is wasted today; worth doing
  with 5 pieces or if the saved files get large.
