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
