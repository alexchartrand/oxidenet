# Results

One entry per trained model: what it was, how it was trained, how strong it is, and what
we learned. Add new runs at the top of "Models". The run folder holds the checkpoints,
`metrics.csv`, `curves.png` and the `config.yaml` that reproduces the run.

**Validation losses are only comparable between runs with the same `min-elo`, `val-fraction`
and `seed`**: those define the validation games. Elo and puzzle scores compare all models.

## Summary

| Run | Model | Params | Data | Trained | Val loss | Policy loss | Top-1 | Top-5 | Value acc | Elo | Puzzles |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [loopnet/20261207-201934](#loopnet-20261207-201934) | LoopNet d512, 12+2 layers | 31.1M | OTB, Elo ≥ 2100 | 0.9 epoch, 600k × 512 | 1.626 | 1.193 | 58.2% | 94.4% | 56.8% | TBD | 70.8% |
| [mlp/20261206-195510](#mlp-20261206-195510) | MLP 2048 × 3 | 19.6M | OTB, Elo ≥ 1800 | 2 epochs, 1.12M × 1024 | 2.114 | 1.660 | 46.6% | 85.5% | 54.2% | TBD | 41.3% |

Val numbers are from `best.pt` (lowest validation loss), on at most 200 validation batches.

## How we measure

- **Elo**: 200 games against Stockfish 19 limited to `UCI_Elo` (10+0.1, `tscale=5`, colors
  alternate, default UCI options), rated with BayesElo as in DeepMind's searchless_chess
  (`elo`, `mm`, `exactdist`, `ratings`) with Stockfish anchored at its `UCI_Elo`.
  `scripts/elo_match.sh ELO 200 runs/<model>/<run>/best.pt` plays the games and rates them;
  PGN and ratings go next to the checkpoint (`match_sf<ELO>.pgn/.txt`). Pick the level with a
  20-game pilot at 1800 first, so the 200-game score lands near 50% (the rating is most
  precise there). Install the tools on a VM with `scripts/setup_eval.sh`. Stockfish's
  `UCI_Elo` is calibrated at longer time controls and against engines (CCRL scale), so the
  number is approximate and not a human Lichess or FIDE rating.
- **Puzzles**: the 10,000 Lichess puzzles of DeepMind's searchless_chess
  (`output/puzzles.csv`), scored as they do: solved only if every solver move matches the
  solution, or the first move that differs mates. The engine plays the UCI move choice
  (mate-in-one, stalemate and repetition filters included).
  `uv run python -m oxidenet.puzzles runs/<model>/<run>/best.pt --out runs/<model>/<run>/puzzles.csv`
  prints accuracy by puzzle rating (`--iterations N` for LoopNet). Starts from the FEN, not
  the PGN, so the network doesn't see the game's earlier positions.
- **Legality**: does the network know the rules without the legal-move mask? The policy is read
  over every move slot (unmasked) on random positions: top-1 legal; top-5 all legal and the
  legal share of the top 5, over positions with at least 5 legal moves. MLP: the policy head.
  LoopNet: its bilinear prior (iteration 0, from the squares alone), since its final policy only
  scores the legal moves it is given. OTB positions come from the run's held-out games.
  `uv run python -m oxidenet.legality runs/<model>/<run>/best.pt --data output/sample.oxg --positions 5000`

## Models

### loopnet-20261207-201934

`runs/loopnet/20261207-201934`, config: `runs/loopnet/20261207-201934/config.yaml`.

- **Model**: LoopNet, a transformer over the 64 squares (dim 512, 8 heads, 12 layers) plus a
  2-layer looped block that refines the legal-move tokens, 1..4 iterations per batch.
  Policy, value (W/D/L). No moves-left head.
- **Data**: OTB database, both players ≥ 2100, 2% of games held out. No endgame games.
- **Training**: 1 epoch planned, batch 512, AdamW peak LR 5e-4 (500 warmup steps, cosine to
  0), AMP + `torch.compile`, GPU VM. Stopped at step ~605k (0.90 epoch, LR already ~1e-5),
  ~24 h. `best.pt` is step 600k.
- **Results**:
  - Val: loss 1.626, policy 1.193, value 0.867, top-1 58.2%, top-5 94.4%, value acc 56.8%.
  - Elo: TBD.
  - Puzzles: 70.8% of DeepMind's 10k (`best.pt`, 4 iterations). By rating: <1000 93.5%,
    1000-1499 82%, 1500-1999 63%, 2000-2499 37%, 2500+ 11%. Per puzzle: `puzzles.csv` in the run.
  - Puzzles by loop iterations (`--iterations`, `puzzles_it<N>.md/.csv` in the run):

    | Iterations | 0 | 1 | 2 | 4 (trained max) | 8 |
    |---|---|---|---|---|---|
    | Solved | 70.6% | 70.8% | 70.8% | 70.8% | 70.8% |
    | Time for 10k (CPU, 4 threads) | 396 s | 511 s | 652 s | 810 s | 1551 s |

    0 → 1 changes 152 puzzles (86 gained, 66 lost); 1 → 2 changes 1; 2, 4 and 8 give
    identical results.
  - Legality (prior, unmasked, 5000 positions; OTB from `sample.oxg` held-out games):
    OTB top-1 legal 25.3%, top-5 all legal 0.0%, top-5 legal share 9.8%; endgames
    (`endgames.oxg`, not trained on) 24.5% / 0.2% / 13.2%.
- **Learned**:
  - The looped block does almost nothing: one iteration adds 0.2 points over the prior alone,
    and further iterations converge to the same moves, even 8, beyond the trained maximum.
    The "more thinking" of brain.md doesn't happen yet; the encoder does the work. So for
    play, `--iterations 1` gives the same strength for less time.
  - Far better at predicting moves than the MLP: top-1 58% vs 47%, top-5 94% vs 86%. It
    passed the MLP's final val loss after only 80k steps (12% of an epoch), though the
    stricter Elo filter (2100) makes its validation games somewhat easier to predict.
  - Still improving when it stopped (val loss -0.01 per 40k steps at the end): no
    overfitting, train loss ≈ val loss. More data / epochs should still help.
  - Value head barely moves (val loss 0.94 → 0.87, accuracy 52% → 57%): game results are
    a noisy target, shared by every position of a game.
  - ~4× slower per sample than the MLP (600k × 512 in 24 h vs 1.12M × 1024 in 5.6 h).
  - Can't finish won games: no mate, often a threefold repetition (see "Lessons across runs").

### mlp-20261206-195510

`runs/mlp/20261206-195510`, config: `runs/mlp/20261206-195510/config.yaml`.

- **Model**: MLP over the board planes, 3 hidden layers of 2048. Policy and value (W/D/L).
- **Data**: OTB database, both players ≥ 1800, 2% of games held out.
- **Training**: 2 epochs, batch 1024, AdamW peak LR 1e-3 (500 warmup steps, cosine to 0),
  AMP, GPU VM, 5.6 h. `best.pt` is the last step.
- **Results**:
  - Val: loss 2.114, policy 1.660, value 0.908, top-1 46.6%, top-5 85.5%, value acc 54.2%.
  - Elo: TBD.
  - Puzzles: 41.3% of DeepMind's 10k (`best.pt`). By rating: <1000 75.2%, 1000-1499 50%,
    1500-1999 24%, 2000-2499 8.6%, 2500+ 2.5%. Per puzzle: `puzzles.csv` in the run.
  - Legality (policy, unmasked, 5000 positions; OTB from `sample.oxg` held-out games):
    OTB top-1 legal 0.0%, top-5 all legal 0.0%, top-5 legal share 0.3%; endgames
    (`endgames.oxg`, not trained on) 0.0% / 0.0% / 0.0%.
- **Learned**:
  - Val loss kept falling until the end, flattening only as the LR decayed: no
    overfitting in 2 epochs (train 2.105, val 2.114).
  - Most of the gain came early: top-1 38.5% after 50k steps, 43.4% after epoch 1, 46.6%
    after epoch 2. The second epoch added ~3 points.
  - Value head plateaued near 0.91 loss / 54% accuracy.
  - Can't finish won games: no mate, often a threefold repetition (see "Lessons across runs").

## Lessons across runs

- **Neither model can finish a won game.** In completely winning positions both keep
  playing without mating, and the game often ends in a threefold repetition. Two causes:
  1. The training data almost never shows the end of a game: most OTB games end by
     resignation, so the network rarely sees how a won position is converted into mate.
  2. When the position is completely winning, nearly every move is good, so the policy
     has no reason to prefer progress towards mate over a move that repeats the position.

  Response (see brain.md, "Endgames: learning to mate"): a repetition filter in the UCI,
  tablebase-perfect mating games mixed into training (`endgame-gen`), and a moves-left head
  to pick the fastest mate. Neither run above has these.

- The architecture matters more than training longer: LoopNet after 0.9 epoch beats the
  MLP after 2 epochs by ~11 points of top-1.
- Neither run overfit. The limit is model size and data, not regularization.
- **Neither model has learned the rules.** Without the legal-move mask, the MLP's top move is
  never legal and LoopNet's prior's only 25% of the time. Illegal logits are masked before the
  loss, so they get no gradient: training only ranks legal moves against each other. The MLP's
  top unmasked slots are mostly moves no piece can make (93% fail queen/knight geometry, e.g.
  a7→g6 for the side to move), left at their initial values while legal logits move. LoopNet's
  prior does better (60% of its top slots are geometrically possible) because it is built from
  square pairs. An auxiliary loss pushing illegal logits down would be needed to teach legality.
- The value head learns little from game results alone; better value targets (search,
  brain.md Phase 2) are likely needed.
