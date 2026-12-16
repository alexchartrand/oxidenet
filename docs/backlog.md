# Backlog

Done items keep the commands and module names of their time; docs/results.md starts with the old → new table.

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

### Move generation

- [x] Precomputed attack tables for knights, kings and pawns; magic or PEXT bitboards
  for sliders. (Fancy magics in `core/src/magic.rs`; PEXT still an option with BMI2.)
- [x] Generate legal moves directly using check and pin masks, rather than
  make → test king in check → unmake.
- [x] Fixed-size stack move list (~256 entries) instead of `Vec`.
- [x] Compact 16-bit move encoding (6 from + 6 to + 4 flags) so en passant, castling
  and promotion are explicit instead of inferred in `make_move`.
- [x] `perft` tests against the standard positions (deep runs:
  `cargo test --release -- --ignored`).
- [x] `criterion` benchmark for speed tracking: `cargo bench` (`benches/movegen.rs`).

## Endgames: learning to mate

See brain.md, "Endgames: learning to mate". Ordered by dependency.

- [x] **Repetition filter in the UCI** (`src/oxidenet/uci.py`). When the value head
  says the side to move is winning, skip moves that recreate an earlier position of
  the game, unless every move does. Test with a KRRK position that cycled.
- [x] **DTM tablebase generator** (`core/src/tablebase.rs`, core crate). Pawnless,
  up to 4 pieces, index with the stronger king in the a1–d1–d4 triangle, 1 byte per
  position, forward iteration to a fixpoint with the legal-move generator, smallest
  endgames first so captures can read the smaller table. Build with `-j 2`.
- [x] **Tablebase self-check tests.** Longest mates: KQK 10, KRK 16, KBNK 33, KQKR 35
  moves; a few spot positions (mate, stalemate, draw by insufficient material after
  a capture).
- [x] **Command-line binary** to build and save the tables (one file per endgame,
  e.g. `KRRvK.dtm`): `tools/dtm-build`, e.g. `cargo run --release -j 2 -p dtm-build
  -- data/tablebases` (all 22 tables, ~1.5 min, 101 MB).
- [x] **Python bindings:** `Tablebase(path).probe_dtm(fen)` and `.best_moves(fen)`
  (`core/src/python.rs`, `_core.pyi`).
- [x] **Endgame game generator → `.oxg`.** Random winning start position (custom
  FEN), attacker picks at random among the lowest-DTM moves, defender plays the
  highest-DTM move, ends in mate. `core/src/endgame.rs` + `tools/endgame-gen`:
  `cargo run --release -j 2 -p endgame-gen --
  data/tablebases data/endgames.oxg --games 100000` (11 endgames in turn, random
  symmetry and attacking color, ~5 s, 2.2M positions, 9 MB; `--seed` reproduces a file).
  Start positions are uniform over table positions, so KRRvK / KQQvK games are short
  (avg 8 / 4 plies); `--long-mates` draws the mate length uniformly first (KRRvK 14,
  KQQvK 9 plies on average, but KRvK and KBNvK get shorter).
- [x] **Mixing endgame games into training** (~5–10% of each batch).
  `--endgames data/endgames.oxg --endgame-fraction 0.07` (`OxgDataset(extra=...)`):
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

## ThinkNet and self-play

See brain.md, "ThinkNet: thinking on the board". Ordered by dependency; steps 1–3 run
locally with a tiny model, the rest on GPU.ai.

### Step 1: endgame sandbox (local, tiny model)

- [x] **Batched self-play actor.** `oxidenet.sandbox.actor`: every ply expands all legal
  moves of all games and evaluates the children in one call (gives the 1-ply targets and the next
  ply's policy for free); `--act prior|lookahead`. The 50-move rule truncates (no move counter
  in the input) and a twofold repetition is a draw by default (`--repetition`). Play many games at once from tablebase start
  positions (KRK, KQK, KRRK), one network call per ply for the whole batch, temperature
  sampling, terminal detection (mate, stalemate, repetition, 50-move rule). Move
  generation in Rust; a Python loop over the Rust `Game` is fine at this size.
- [x] **Replay buffer** of (position, legal mask, policy target, value target) from the
  last N generations, in memory (small: endgame positions only).
- [x] **TD value targets** with the board flip (target −V(s′), exact −1 / 0 at
  terminals) and a discount γ. `--value-target td` (`--lam`), `nstep`, `max`
  (max over every child). Compared so far: TD(0) with the raw policy acting doesn't start,
  `max` with the lookahead actor does (results.md). Still to compare: n-step / TD(λ) with the
  lookahead actor.
- [x] **1-ply policy-improvement target:** π_target ∝ softmax(−V(child)/τ) over every
  legal move, cross-entropy on the policy.
- [x] **Training loop:** alternate generate → train, checkpoint per generation.
  `uv run python -m oxidenet.sandbox` (defaults: `--value-target max --act lookahead`), with
  a DTM curriculum on the start positions (`--start-dtm`, `--start-dtm-step`).
- [x] **Tablebase evaluation per generation:** value vs exact DTM (sign accuracy, and
  correlation with γ^DTM), mate rate and excess length against a perfect defender
  (shares code with the "Mate test" item above).
- [x] **Experiment:** policy gradient (actor-critic) vs the 1-ply target, from the same
  start; record in results.md. `--policy-loss pg` (importance-weighted, `--entropy-weight`,
  `--is-clip`). From gen 15 of curriculum-max-lookahead the 1-ply target wins clearly;
  on-policy pg collapses into repetition draws (results.md).

### Step 2: ThinkNet v1 (sandbox first)

- [x] **Model** (`oxidenet.models.thinknet`): encoder (LoopNet's square transformer),
  K root lines of depth D following the policy, memory tokens (pooled encoding, value,
  terminal flag, ply and line embeddings), reader transformer → final policy and
  value. Lines advance in parallel, one batched encoder call per ply
  (`oxidenet.sandbox.thinker`). The prior is a LoopNet run for `--prior-iterations`
  (0 = bilinear prior; a LoopNet warm start needs the iterations it was trained with:
  ft-1ply's iteration-0 value only reaches 12% lookahead mate vs 73% at 1). A line
  position's value comes from the rollout's network call and is stored with the
  lines (data, like the moves); the pooled encoding is recomputed with gradients.
  The reader starts as the identity on the prior (zero-initialised move head).
  `uv run python -m oxidenet.sandbox --model thinknet --act thinker --lines 4 --line-depth 4`.
- [x] **Self-amplification targets:** `--final-target 1ply|budget|mix` (budget: the
  thinker with `--budget-scale` × K and × D at the same root, recorded in self-play);
  prior distilled from the reader's final policy, detached (`--prior-target final`, or
  `1ply`). Both values trained on the value target.
- [x] **Option to encode rollout positions under `no_grad`** (`--no-line-grad`;
  2.3× faster training step on CPU at batch 128, K = D = 4).
- [x] **Ablation:** shuffled / zeroed memory must hurt. Mate-in-n solved vs D.
  `uv run python -m oxidenet.sandbox.ablation <gen.pt> --depths 0,1,2,4,8`; every
  generation also logs `thinker/` and `thinker_nomem/` mate tests. think-ft-lookahead
  (results.md): memory dropped 97% to 69% mate, shuffled 53%, so the reader uses the
  lines; but D = 1 gives all the gain, depth isn't used yet (1-ply target).
- [x] **Self-amplification vs 1-ply target** (think-mix vs think-1ply-ctrl, results.md):
  mix helps a little on long mates (+9 points at mate in 7), but depth beyond D = 2 is
  still unused.
- [x] **Make depth pay.** The targets were 1-ply or the same reader with a bigger budget, so
  nothing rewarded depth. Built and run (results.md):
  - `--final-target backup` (and `--value-target backup`): softmax over the lines' D-ply backup,
    the value at each line's end (root's point of view, γ per ply, exact at an end), min over the
    defender's branches; the 1-ply q for moves without lines (`targets.line_backup`).
  - `--wide`: full width at ply 1, every legal move's child (value and result) is added to its move
    token in the reader (removes the top-K cap on mate in 1).
  - `--branch B`: each line splits on the defender's top-B replies at ply 2 (K × B lines).
    The check (`uv run python -m oxidenet.sandbox.defense <gen.pt>`, results.md) says this is a
    small lever: the prior's top reply is already the best one 88% of the time (97% in its top 2).
  - [x] Run from think-mix gen 20: `--final-target backup --value-target backup --wide` with
    and without `--branch 2`, then the ablation with `--positions 100`, mate in 3 to 7
    (results.md): with `--branch 2` depth pays (D = 4 beats D = 1 by 7 to 20 points, think-mix
    by 13 to 20); without it the target overfits to D = 4 and the value head degrades.
  - [x] Equal-compute check: ablation of think-mix gen 20 with `--lines 8`, and of b2 gen 20
    with `--branch 1`; mate in 1 and 2 with `--wide` (results.md): the gain is from training
    (b2 at 4 lines still +10 to +16 over think-mix; think-mix gains nothing from 8 lines), and
    `--wide` takes mate in 1 to 100%.
  - [x] Why branching helps in training but not at play: the branch is on the attacker's reply at
    defender-to-move roots (prior's top reply best 65%, vs 88% for the defender), where B = 1 makes
    an optimistic value target (`scripts/branch_target_check.py`, results.md). `--branch 3` run:
    +2 to +14 points over b2 at D = 4, smaller steps.
  - [x] Branching on real chess positions against Stockfish (`scripts/chess_branch_check.py`,
    results.md): a min over the replies makes the target pessimistic, even adaptive or gated; a
    prior-weighted mean beats one line. Moved to step 3 as `--branch-backup mean`.
  - Dropped: branching for the target only while acting with B = 1 (the gain is from the targets:
    b2 read with 4 lines keeps +10 to +16 over think-mix, and self-play plays the branches anyway);
    branching the attacker again at ply 4 (fixes the sandbox's defender-root optimism only, and a
    min overcorrects in chess); adaptive reply sets (with a mean, top 2 does as well as the mass set).

### Step 3: warm start on full games

What the sandbox says carries over: depth paid only with the backup target and branching; without
branching the target overfit to the trained D and the value head degraded. In real chess a min over
the replies overcorrects and a prior-weighted mean is the backup that helps (about a point). There is
no tablebase in full chess: lines rarely end in mate, so the targets rest on the value head scoring
itself. Value drift is the main risk; anchor it and measure it against Stockfish.

The backup target's argmax is a hand-built backup: a training target and a diagnostic only, never
the move picker at play time (the reader picks).

#### Phase 0: code (local, tiny smoke tests on `data/sample.oxg`)

- [x] **`--branch-backup min|mean`**: back up the opponent's branches with a prior-weighted mean
  of the line ends (default min, kept for the sandbox), with `--branch 2`. On 3000 real positions
  (LoopNet prior) the mean over the top 2 keeps z unbiased and cuts the policy target's bad picks
  from 13.3% to 12.4% against one line; the min makes them worse at any B (results.md).
  `play_lines` keeps each branch's reply probability (`LineArrays.reply_prob`); `line_backup(...,
  reply_prob, how)` and `make_samples(branch_backup=)` use it.
  - [x] Optional, no training: `scripts/branch_target_check.py` now also prints "B=2 mean" and
    "B=3 mean" rows (script ready, not run): does the mean still fix the sandbox's optimistic
    defender-root targets as the min does?
- [x] **ThinkNet in `uci.py` and `puzzles.py`**: `load_model` takes ThinkNet checkpoints;
  `--lines K --depth D --branch B --wide` and `--memory none|shuffle` for the ablation (UCI
  options Lines, Depth, Branch, Wide); `--fresh-reader` wraps a LoopNet in a ThinkNet with a new
  reader (`models.thinknet_from_loopnet`, also for the trainer's warm start). `Engine.choose`
  moves a batch of games with one network call (one think); puzzles are solved in lockstep
  batches (`--batch`, `--device cuda`). `MAX_MOVES` is now 218 (full chess). ThinkNet has no
  moves-left head: compare with LoopNet at `--moves-left-margin 0` (first 1000 puzzles: 72.5%,
  vs 72.4% with it, 11 puzzles differ).
- [x] **Full-chess trainer** `oxidenet.thinktrain` (`--init-from` a LoopNet checkpoint, the reader
  new, or a ThinkNet to continue), in generations: N roots (OTB positions replayed with their game's
  history, `PositionSet.games`; puzzle positions with `--puzzles --puzzle-fraction`) → 1-ply
  expansion and K × B lines with the current network (no grad) → backup targets (`--branch-backup`,
  `--tau 0.05`, `--gamma 1`) → replay buffer → M training steps. Reuses the sandbox's `thinker`,
  `actor`, `buffer`. Losses: final policy to the backup target, prior distilled from the final
  policy, values to z; anchors `--human-weight 0.1` (prior on the human move) and
  `--result-weight 0.1` (prior value on the game result), OTB roots only; `--puzzle-weight`
  (final policy on the solution move, 0 by default: phase 3). Eval each generation on held-out
  OTB roots: top-1 vs the human move (prior, final), drift z − V_prior; `--eval-puzzles`: puzzle
  accuracy of the prior, thinker and thinker without memory (`--memory prior` in uci/puzzles).
  Open knobs for phase 1: tau, gamma, roots and steps per generation, lr.
- [x] **Puzzle training set:** `scripts/build_puzzle_set.py` on the Lichess puzzle DB (CC0),
  downloaded on the instance, without DeepMind's 10k evaluation puzzles (by id and FEN), rating
  deviation ≤ 100 and ≥ 100 plays, shuffled; `puzzles-heldout.csv` (5k) and `puzzles-train.csv`.
  The trainer reads the first `--puzzle-limit` (200k) of the train file.

#### Phase 1: checks before training (GPU.ai, ~1 h)

- [x] **Is the target better than the prior?** Puzzle accuracy of the backup target's argmax,
  B = 1 / B = 2 min / B = 2 mean, D = 1, 2, 4, 8, against the prior's 72.9%. If it doesn't beat
  the prior at D = 4, the reader has nothing to learn from it: fix the target first (K, D, value).
  Yes (`scripts/target_puzzle_check.py`, results.md): prior 73.3% (same rules), D = 4 B = 2 mean
  85.2%, min 83.4%, B = 1 82.1%; D = 8 is worse than D = 4 in every variant.
- [x] **Throughput** at d512, K = 4, D = 4, B = 2, `--wide` (~70 encodings per root): roots per
  second, which sets N and M per generation. Smoke run (RTX 3090, `--amp`): 512 roots think in
  ~11 s (~47 roots/s, Python-bound: move generation and the line loop), 20 steps of 128 in ~11 s.
  After one generation the held-out targets are optimistic: drift z − V_prior +0.11 (the max over
  moves of noisy values); watch it over generations.
  Done (results.md): 4096 roots think in ~84 s (~48 roots/s), 200 steps of 128 in ~95 s, ~3.2 min
  per generation; drift +0.14 after generation 1, +0.11 after 2.
- [x] The optional sandbox check above (`branch_target_check.py` with the mean): the mean does not fix
  the sandbox's optimistic defender-root targets (bias stays at B = 1's level), the min does.

#### Phase 2a: fix the trainer before the A/B (GPU.ai, ~2-3 h)

Pre-check on the throughput run's checkpoints (K = 4, D = 4, B = 2 mean, `--wide`; first 2000 puzzles,
1024 held-out OTB roots): training with the phase 1 settings makes the LoopNet worse.

| | Gen 0 (LoopNet) | Gen 1 | Gen 2 |
|---|---|---|---|
| Puzzles, prior | 72.8% | 68.9% | 66.5% |
| Puzzles, thinker / without memory | 72.8% / 72.8% | 67.9% / 67.9% | 66.4% / 66.4% |
| Top-1 vs human move, prior | 57.1% | 45.1% | 47.7% |
| Mean V_prior on the held-out roots | +0.01 | +0.11 | +0.18 |

Likely causes, to test: the policy target softmax(q / tau) ignores the prior (in quiet positions it
ranks value noise); z is a max over noisy values, so it is biased upwards and feeds back; the prior
distills a reader that has learned nothing yet.

- [x] **Trainer options** (`thinktrain`, with tests): policy target proportional to prior x exp(q / tau);
  z = the mean of q under the policy target instead of the max; reader-only warm-up (the LoopNet
  frozen for the first generations).
- [x] **Log a generation 0 row and the mean V_prior** (the drift z - V_prior hides the inflation: V_prior
  rises towards z).
- [x] **Target check without training:** puzzle accuracy and human top-1 of the new target's argmax for
  a few tau, against the prior (73.3%) and the old target (85.2%); bias of z against V_prior.
  Done (`scripts/target_tau_check.py`): prior x exp(q / 0.2) 89.1% on puzzles, human top-1 60.6% (prior
  57.7%, old target 32.8%), z bias +0.024 (max: +0.129). Tau 0.2 for the pilots.
- [x] **Pilots** of 4-5 generations, B = 2 mean: warm-up alone, then warm-up + the new targets.
  Done (results.md): the new targets fix the policy (prior 78.9%, thinker 82.4% on 2000 puzzles); the
  value still inflates (+0.09 after 3 unfrozen generations), also with `--result-weight 1` (+0.08).
- [x] **Stop the value inflation.** Anchors on 512 fresh OTB positions per step (`--anchor-batch 512`) stop the
  memorising but not the drift (V_prior +0.09 at generation 5). Without puzzle roots (their z averages
  ~+0.7) the drift mostly goes, but so does the puzzle gain (thinker 71.8%). Puzzle roots for the policies
  only (`--no-puzzle-value`) keep both: no trend over 10 generations (+0.01 to +0.05).
- [x] Go to 2b: the criteria are met by pilot-policypuzzles at generation 10 (2000 puzzles): prior 79.0% (LoopNet
  72.8%), thinker 85.6%, without memory 79.7%, mean V_prior +0.033 (LoopNet +0.014) without a trend.
- [ ] Optional: the WDL encoding of z teaches a balanced position as a sure draw; may be why the held-out
  result loss stays above the LoopNet's (0.91 vs 0.84).

#### Phase 2b: does thinking help on ordinary positions, then is branching worth it (GPU.ai)

2a's last pilot (`runs/phase2a/pilot-policypuzzles/gen-010.pt`) already is the B = 2 mean run, at 10
generations. So check that network first, and train only the run it has to be compared with.

**1. Check the 2a checkpoint** (no training). 2a measured puzzles only, and trained on puzzle roots.

- [x] `scripts/experiments/thinker_stockfish_check.py`: the moves (regret against Stockfish) and values (against
  Stockfish's E directly) of the prior, the thinker at D = 1, 2, 4, 8, read with B = 1, with the memory
  dropped, and of the training target, on the 3000 roots `chess_branch_check.py` analysed; the same rows on
  puzzles. Paired differences with 95% intervals, over all roots and over the 849 balanced ones (63% of the
  roots are decided, |E| > 0.95: nearly every move keeps the result there). Smoke-tested locally on 12 roots.
- [x] Run it on the LoopNet and gen-010 (GPU instance, with `setup_eval.sh`'s Stockfish; 45 min, mostly the
  puzzles). Keep the `--cache` file: step 2 then only searches the new network's moves.

      uv run --with chess python scripts/experiments/thinker_stockfish_check.py runs/best.pt \
          runs/phase2a/pilot-policypuzzles/gen-010.pt --roots runs/chess-branch/result2.json --device cuda \
          --stockfish ~/.local/opt/stockfish/stockfish/stockfish-linux-x86-64-universal --workers 8 \
          --cache runs/phase2b/sf_moves.json --puzzles data/puzzles.csv --out runs/phase2b/check-2a.json

- [x] Pass: on the balanced positions the thinker's regret is below its prior's and the LoopNet's, D = 4 beats
  D = 1, dropping the memory hurts, and the values agree with Stockfish as well as the LoopNet's. Watch for
  backup-wide's failure: only the trained D works, value correlation with Stockfish falls.
  If it fails, fix that before any A/B.
  Not a clear pass (results.md): thinking beats its prior and needs its memory, but its gain over the LoopNet on
  balanced positions is not established (-0.005 [-0.014, +0.003]). On puzzles everything passes (+11.9 points).

**2. Train B = 1** (run anyway, as it is cheap). Is branching worth twice the lines?

- [x] One run with the pilot's settings, seed and LoopNet, 10 generations (under 1 h): `configs/thinknet/phase2b.yaml`
  with `thinking.branch=1 training.generations=10`. Needs a new GPU.ai instance (thinknet-day is closed): `otb.oxg`,
  `puzzles-train.csv`, `puzzles.csv` and the LoopNet to copy there. The trainer was refactored after the pilot:
  check that the generation 0 row matches the pilot's.
- [x] The readings of step 1 on it, against gen-010.
- [x] Decide: B = 2 mean stays if it is clearly ahead on ordinary positions or holds up better across D. One
  seed each: gaps under ~1 point are a tie, then take B = 1 (half the lines).
  **B = 1** (`runs/phase2b/b1`): a tie on ordinary positions (-0.003 [-0.007, +0.001]) and puzzles (+0.5 points).
- [ ] Read b1 at D = 1, 2, 8 with `--branch 1`: its depth rows were read with B = 2, which it never saw.
- [ ] **Before phase 3: close the gap between the thinker and its target** on ordinary positions (it gets about half of
  the gain its target offers), and keep the prior from falling below the LoopNet there. To try: more generations,
  a smaller puzzle share, a larger reader.

#### Phase 2c: make the reader use its memory (GPU.ai)

The thinker changes the prior's move in ~4% of the ordinary positions and gets about half of its target's gain. Its root
tokens were z0, the prior's refined state, which already holds the prior's conclusion. All runs from the LoopNet
with b1's settings and seed (`configs/thinknet/phase2c.yaml`); b1 is the baseline.

- [x] **Options** (with tests): `model.reader_input=encoder` (the reader's root tokens are the encoder's squares and the
  legal moves built from them, not z0); `training.q_weight` (auxiliary loss: the reader predicts each move's
  q_backup; in each root the moves with lines weigh as much as all the others); `model.loop_layers=0
  model.prior_iterations=0` drops the LoopNet's looped block in a warm start. Logged: `val/changed` (share of roots
  where the final top move isn't the prior's), `val/q`. The prior's logits stay in the final policy's sum: the
  target is prior x exp(q / tau), so the correction to learn is q / tau.
- [x] **Is the looped block needed?** No (results.md): without it the LoopNet's policy and value are nearly the same.
- [x] **Test 1, the input:** `encoder` (no z0), then `encoder-q` (no z0, with the q loss), against b1.
- [x] **Test 2, the parameters:** `no-loop`: the looped block's 4.2M parameters go to the reader (4 layers instead of
  2, same total), against `encoder-q`.
- [x] Readings: `thinker_stockfish_check.py` on each. Pass: lower regret than b1's thinker (0.0496; its target 0.043).
  A higher `val/changed` or a larger loss without memory alone is not a pass.
  Results (results.md): z0 alone changes nothing; the q loss helps (puzzles +2.0 points over b1, regret -0.0026, not
  yet significant); no-loop ties encoder-q and is 18% faster. No pass on regret yet, one seed each.
- [x] Next: longer runs (20+ generations) of encoder-q and no-loop, and a second seed, to separate them on
  ordinary positions. Try a larger `training.q_weight`.
  `runs/phase2c/long/`: encoder-q and no-loop with seeds 0 and 1, and no-loop-q3 (`training.q_weight=3.0`), 20
  generations each. Results (results.md): no gain from 10 to 20 generations (puzzles flat at ~87%); the prior drifts
  below the LoopNet's on ordinary positions (4 runs of 5) and its targets with it; seeds differ as much as the models,
  so encoder-q and no-loop stay tied (no-loop kept: 18% faster); q_weight 3 changes nothing.
- [ ] Hold the prior: more `freeze_prior` generations, a KL to the LoopNet's prior, or the prior frozen throughout,
  10 generations, no-loop, two seeds. Pass: the prior no worse than the LoopNet's and lower thinker regret than b1.

**3. Optional (left from 2b)**

- [ ] B = 2 min (`targets.branch_backup=min`), last: untrained, its target is worse than B = 1's on ordinary
  positions (bad picks 14.7% vs 13.3%; mean 12.4%).
- [ ] 10 more generations of the winner: slow value drift after generation 10 hasn't been checked.

#### Phase 3: puzzle labels

- [ ] Continue the winning run with the puzzles' forced lines as labels: CE on the solver's moves,
  and on the defender's moves too (teaches the prior the refutations the lines must explore).
  With vs without, on the held-out puzzles and DeepMind's 10k.
- [ ] **UCI and puzzle eval with `--lines K --depth D`**; puzzle accuracy vs K and D.

#### Phase 4: Elo

- [ ] Elo match of the best thinker against Stockfish near 2300 (LoopNet: 2263), after checking
  the thinking time per move fits 10+0.1.

### Step 4: full self-play on GPU.ai

- [ ] **Self-play actors in Rust** with batched inference (~1000 games in parallel),
  start positions from random human-DB positions, temperature and noise.
- [ ] **Learner + replay buffer** of the last generations, a small anchor share of
  supervised data.
- [ ] **Gated promotion:** a new network replaces the current one only if it wins a
  match (SPRT).

### Later

- [ ] **Network-chosen branches:** the network picks which opponent replies to branch on (the
  prior's top B is built, `thinking.branch`).
- [ ] **Learned expansion and halting:** the reader picks which line to extend next and
  when to stop, trained with RL (reward: improvement of the final decision).
